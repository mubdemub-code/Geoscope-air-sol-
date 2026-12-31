/**
 * geoscope_baker — Baker d'irradiance indirecte diffuse "Afterlight" pour GeoScope (Three.js r188)
 *
 * Responsabilités d'éclairage :
 * - Précalcule UNIQUEMENT l'irradiance indirecte diffuse (ciel gradué + rebonds solaires/latérite).
 * - Le soleil direct dynamique (DirectionalLight + ombres) et les reflets spéculaires
 *   (PMREM / getIBLRadiance) restent calculés en temps réel dans Three.js.
 * - Unité de sortie : irradiance linéaire E = (pi / N) * sum(L_i).
 *   lightMapIntensity recommandé dans Three.js r188 : 0.78 (aligné sur environmentIntensity = 0.85).
 *
 * Convention verticale UV (alignée sur Three.js DataTexture flipY = false) :
 * - xatlas place l'origine (0, 0) sur la ligne y = 0.
 * - L'écriture binaire RGBA16F stocke la ligne y = 0 en premier (img[y * W + x]).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <embree4/rtcore.h>
#include <nlohmann/json.hpp>
#include "xatlas.h"

#ifdef GEOSCOPE_USE_OIDN
#include <OpenImageDenoise/oidn.hpp>
#endif

using json = nlohmann::json;
namespace fs = std::filesystem;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
  Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
  Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

static inline float dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
static inline float length(const Vec3& a) { return std::sqrt(dot(a, a)); }
static inline bool isFiniteVec3(const Vec3& v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
static inline Vec3 normalize(const Vec3& a) {
  float l = length(a);
  return l > 1e-8f ? a * (1.0f / l) : Vec3{0.0f, 1.0f, 0.0f};
}
static inline Vec3 lerp3(const Vec3& a, const Vec3& b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  return a * (1.0f - t) + b * t;
}
static inline Vec3 clampRadiance(const Vec3& v, float maxVal) {
  if (!isFiniteVec3(v)) return {0.0f, 0.0f, 0.0f};
  float m = std::max({v.x, v.y, v.z});
  if (m > maxVal && m > 1e-6f) return v * (maxVal / m);
  return {std::max(0.0f, v.x), std::max(0.0f, v.y), std::max(0.0f, v.z)};
}

// Conversion IEEE 754 float32 -> binary16 (little-endian uint16_t)
static uint16_t floatToHalf(float f) {
  if (!std::isfinite(f)) return 0u;
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(uint32_t));
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000u;
    int32_t shift = 14 - exp;
    return uint16_t(sign | (mant >> shift));
  } else if (exp >= 31) {
    return uint16_t(sign | 0x7bffu);
  }
  return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

static uint32_t pixelSeed(uint32_t gi, uint32_t x, uint32_t y) {
  uint32_t h = gi * 73856093u ^ x * 19349663u ^ y * 83492791u ^ 0x9e3779b9u;
  h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
  return h;
}

static void embreeErrorCallback(void*, enum RTCError code, const char* str) {
  std::cerr << "[Embree ERROR " << int(code) << "] " << (str ? str : "(sans message)") << "\n";
}

static bool writeBinaryFile(const fs::path& path, const void* data, size_t bytes, bool noOverwrite) {
  if (noOverwrite && fs::exists(path)) {
    std::cerr << "REFUS: le fichier cible existe déjà (--no-overwrite) : " << path << "\n";
    return false;
  }
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    std::cerr << "ERREUR: impossible d'ouvrir en écriture : " << path << "\n";
    return false;
  }
  ofs.write(reinterpret_cast<const char*>(data), std::streamsize(bytes));
  ofs.flush();
  if (!ofs.good()) {
    std::cerr << "ERREUR: échec d'écriture binaire : " << path << "\n";
    return false;
  }
  return true;
}

static bool writeTextFile(const fs::path& path, const std::string& content, bool noOverwrite) {
  if (noOverwrite && fs::exists(path)) {
    std::cerr << "REFUS: le fichier cible existe déjà (--no-overwrite) : " << path << "\n";
    return false;
  }
  std::ofstream ofs(path, std::ios::trunc);
  if (!ofs.is_open()) {
    std::cerr << "ERREUR: impossible d'ouvrir en écriture : " << path << "\n";
    return false;
  }
  ofs << content;
  ofs.flush();
  if (!ofs.good()) {
    std::cerr << "ERREUR: échec d'écriture texte : " << path << "\n";
    return false;
  }
  return true;
}

struct BakeMesh {
  std::string id;
  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<uint32_t> indices;
  Vec3 albedo;
  float metalness = 0.0f;
  float roughness = 1.0f;
  // Après xatlas
  std::vector<float> outPos;
  std::vector<float> outNor;
  std::vector<float> outUv1;
  std::vector<uint32_t> outIdx;
  int lmW = 0, lmH = 0;
};

struct SunParams {
  bool enabled = false;
  Vec3 dir{0.58f, 0.42f, -0.69f};
  Vec3 radiance{0.0f, 0.0f, 0.0f};
};

// Ciel physique saison sèche Grand Katanga : zénith bleu frais -> horizon doré + léger halo solaire
static Vec3 evalSkyRadiance(const Vec3& dir, const Vec3& baseSky, const SunParams& sun) {
  float h = std::clamp(dir.y, 0.0f, 1.0f);
  float horizonMix = std::pow(1.0f - h, 2.2f);
  Vec3 zenith = baseSky * Vec3{0.72f, 0.90f, 1.24f};
  Vec3 horizon = Vec3{0.68f, 0.62f, 0.54f};
  Vec3 col = lerp3(zenith, horizon, horizonMix * 0.72f);

  if (sun.enabled) {
    float mu = std::max(0.0f, dot(dir, sun.dir));
    float mie = std::pow(mu, 10.0f) * 0.14f;
    col += Vec3{1.0f, 0.80f, 0.56f} * mie;
  }
  return col;
}

static Vec3 cosineSampleHemisphere(const Vec3& n, float u1, float u2) {
  float r = std::sqrt(u1);
  float phi = 6.28318530718f * u2;
  float lx = r * std::cos(phi);
  float ly = r * std::sin(phi);
  float lz = std::sqrt(std::max(0.0f, 1.0f - u1));
  Vec3 up = std::fabs(n.y) < 0.99f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
  Vec3 t = normalize(cross(up, n));
  Vec3 b = cross(n, t);
  return normalize(t * lx + b * ly + n * lz);
}

static bool intersectRay(RTCScene rtcScene, const Vec3& o, const Vec3& d,
                         unsigned& geomID, unsigned& primID, float& u, float& v, float& tfar) {
  RTCRayHit rh{};
  rh.ray.org_x = o.x; rh.ray.org_y = o.y; rh.ray.org_z = o.z;
  rh.ray.dir_x = d.x; rh.ray.dir_y = d.y; rh.ray.dir_z = d.z;
  rh.ray.tnear = 2e-3f;
  rh.ray.tfar = 1e5f;
  rh.ray.mask = 0xffffffff;
  rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
  rtcIntersect1(rtcScene, &rh);
  if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID) return false;
  geomID = rh.hit.geomID;
  primID = rh.hit.primID;
  u = rh.hit.u;
  v = rh.hit.v;
  tfar = rh.ray.tfar;
  return true;
}

static bool occludedRay(RTCScene rtcScene, const Vec3& o, const Vec3& d, float maxDist = 1e5f) {
  RTCRay ray{};
  ray.org_x = o.x; ray.org_y = o.y; ray.org_z = o.z;
  ray.dir_x = d.x; ray.dir_y = d.y; ray.dir_z = d.z;
  ray.tnear = 2e-3f;
  ray.tfar = maxDist;
  ray.mask = 0xffffffff;
  rtcOccluded1(rtcScene, &ray);
  return ray.tfar < 0.0f;
}

static Vec3 traceIndirect(RTCScene rtcScene, const std::vector<BakeMesh>& meshes,
                          const Vec3& p, const Vec3& n, const Vec3& skyColor,
                          const SunParams& sun, int bounces, std::mt19937& rng) {
  const float INV_PI = 0.31830988618f;
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  Vec3 throughput{1, 1, 1};
  Vec3 radiance{0, 0, 0};
  Vec3 curP = p + n * 2.5e-3f;
  Vec3 curN = n;

  for (int b = 0; b < bounces; ++b) {
    Vec3 dir = cosineSampleHemisphere(curN, dist(rng), dist(rng));
    unsigned gID = 0, pID = 0;
    float u = 0, v = 0, tfar = 0;
    if (!intersectRay(rtcScene, curP, dir, gID, pID, u, v, tfar)) {
      radiance += throughput * evalSkyRadiance(dir, skyColor, sun);
      break;
    }
    if (gID >= meshes.size()) break;
    const auto& hm = meshes[gID];
    if (size_t(pID) * 3 + 2 >= hm.outIdx.size()) break;

    uint32_t i0 = hm.outIdx[pID * 3 + 0];
    uint32_t i1 = hm.outIdx[pID * 3 + 1];
    uint32_t i2 = hm.outIdx[pID * 3 + 2];
    size_t vCount = hm.outNor.size() / 3;
    if (i0 >= vCount || i1 >= vCount || i2 >= vCount) break;

    float w = 1.0f - u - v;
    Vec3 hn{
      w*hm.outNor[i0*3+0] + u*hm.outNor[i1*3+0] + v*hm.outNor[i2*3+0],
      w*hm.outNor[i0*3+1] + u*hm.outNor[i1*3+1] + v*hm.outNor[i2*3+1],
      w*hm.outNor[i0*3+2] + u*hm.outNor[i1*3+2] + v*hm.outNor[i2*3+2]
    };
    hn = normalize(hn);
    if (dot(hn, dir) > 0.0f) hn = hn * -1.0f;

    curP = curP + dir * tfar + hn * 2.5e-3f;
    curN = hn;
    Vec3 diffAlbedo = hm.albedo * (1.0f - hm.metalness);
    throughput = throughput * diffAlbedo;

    // Rebond solaire indirect réel (NEE) : uniquement sur les surfaces rebondies (jamais direct primaire)
    if (sun.enabled) {
      float ndl = dot(curN, sun.dir);
      if (ndl > 0.0f && !occludedRay(rtcScene, curP, sun.dir)) {
        radiance += throughput * sun.radiance * (ndl * INV_PI);
      }
    }

    if (std::max({throughput.x, throughput.y, throughput.z}) < 1e-3f) break;
  }
  return clampRadiance(radiance, 6.0f);
}

static void dilate(std::vector<Vec3>& img, std::vector<uint8_t>& mask, int w, int h, int passes) {
  std::vector<Vec3> nextImg = img;
  std::vector<uint8_t> nextMask = mask;
  const int dx[4] = {1, -1, 0, 0};
  const int dy[4] = {0, 0, 1, -1};
  for (int p = 0; p < passes; ++p) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        int idx = y * w + x;
        if (mask[idx]) continue;
        Vec3 sum{0, 0, 0};
        int cnt = 0;
        for (int k = 0; k < 4; ++k) {
          int nx = x + dx[k], ny = y + dy[k];
          if (nx >= 0 && nx < w && ny >= 0 && ny < h && mask[ny * w + nx]) {
            sum += img[ny * w + nx];
            cnt++;
          }
        }
        if (cnt > 0) {
          nextImg[idx] = sum * (1.0f / float(cnt));
          nextMask[idx] = 1;
        }
      }
    }
    img = nextImg;
    mask = nextMask;
  }
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: geoscope_baker <scene.json> <output_dir> [--require-oidn] [--no-overwrite]\n";
    return 1;
  }
  std::string inputPath = argv[1];
  fs::path outDir = argv[2];
  bool requireOidn = false;
  bool noOverwrite = false;
  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--require-oidn") requireOidn = true;
    else if (arg == "--no-overwrite") noOverwrite = true;
    else {
      std::cerr << "Option inconnue : " << arg << "\n";
      return 1;
    }
  }

  fs::create_directories(outDir / "lightmaps");
  fs::create_directories(outDir / "geometry");

  std::ifstream ifs(inputPath);
  if (!ifs.is_open()) {
    std::cerr << "Impossible d'ouvrir " << inputPath << "\n";
    return 1;
  }
  json sceneJson;
  try {
    sceneJson = json::parse(ifs);
  } catch (const std::exception& e) {
    std::cerr << "JSON invalide : " << e.what() << "\n";
    return 1;
  }

  Vec3 skyColor{
    sceneJson["sky"]["colorLinear"][0].get<float>(),
    sceneJson["sky"]["colorLinear"][1].get<float>(),
    sceneJson["sky"]["colorLinear"][2].get<float>()
  };

  SunParams sun;
  if (sceneJson.contains("sun") && sceneJson["sun"].is_object()) {
    const auto& js = sceneJson["sun"];
    if (js.contains("direction") && js["direction"].size() == 3 &&
        js.contains("colorLinear") && js["colorLinear"].size() == 3) {
      sun.dir = normalize({
        js["direction"][0].get<float>(),
        js["direction"][1].get<float>(),
        js["direction"][2].get<float>()
      });
      float inten = js.value("intensity", 0.0f);
      // Pondération douce (0.65) pour un rebond chaud naturel sans surexposer sous les auvents
      sun.radiance = {
        js["colorLinear"][0].get<float>() * inten * 0.65f,
        js["colorLinear"][1].get<float>() * inten * 0.65f,
        js["colorLinear"][2].get<float>() * inten * 0.65f
      };
      sun.enabled = inten > 0.0f;
    }
  }

  int samples = std::max(1, sceneJson["bakeParams"].value("samples", 64));
  int bounces = std::max(1, sceneJson["bakeParams"].value("bounces", 3));
  int dilatePasses = std::max(0, sceneJson["bakeParams"].value("dilatePasses", 6));
  uint32_t targetRes = uint32_t(std::max(16, sceneJson["bakeParams"].value("resolution", 128)));
  std::string sceneHash = sceneJson.value("sceneHash", "");

  std::vector<BakeMesh> meshes;
  for (const auto& jm : sceneJson["meshes"]) {
    BakeMesh m;
    m.id = jm["id"].get<std::string>();
    m.positions = jm["positions"].get<std::vector<float>>();
    m.normals = jm["normals"].get<std::vector<float>>();
    m.indices = jm["indices"].get<std::vector<uint32_t>>();
    if (m.positions.empty() || m.positions.size() % 3 != 0 ||
        m.normals.size() != m.positions.size() ||
        m.indices.empty() || m.indices.size() % 3 != 0) {
      std::cerr << "ERREUR: géométrie source invalide pour " << m.id << "\n";
      return 1;
    }
    size_t srcVerts = m.positions.size() / 3;
    for (uint32_t idx : m.indices) {
      if (idx >= srcVerts) {
        std::cerr << "ERREUR: indice source hors bornes pour " << m.id << "\n";
        return 1;
      }
    }
    m.albedo = {
      jm["material"]["albedoLinear"][0].get<float>(),
      jm["material"]["albedoLinear"][1].get<float>(),
      jm["material"]["albedoLinear"][2].get<float>()
    };
    m.metalness = jm["material"].value("metalness", 0.0f);
    m.roughness = jm["material"].value("roughness", 1.0f);
    meshes.push_back(std::move(m));
  }

  if (meshes.empty()) {
    std::cerr << "ERREUR: aucun maillage dans scene.json\n";
    return 1;
  }

  // 1. Dépliage UV xatlas individuel + validation stricte de la topologie
  for (auto& m : meshes) {
    xatlas::Atlas* atlas = xatlas::Create();
    if (!atlas) {
      std::cerr << "ERREUR: xatlas::Create a échoué pour " << m.id << "\n";
      return 1;
    }
    xatlas::MeshDecl md;
    uint32_t srcVertCount = uint32_t(m.positions.size() / 3);
    md.vertexCount = srcVertCount;
    md.vertexPositionData = m.positions.data();
    md.vertexPositionStride = 3 * sizeof(float);
    md.vertexNormalData = m.normals.data();
    md.vertexNormalStride = 3 * sizeof(float);
    md.indexCount = uint32_t(m.indices.size());
    md.indexData = m.indices.data();
    md.indexFormat = xatlas::IndexFormat::UInt32;

    xatlas::AddMeshError addErr = xatlas::AddMesh(atlas, md);
    if (addErr != xatlas::AddMeshError::Success) {
      std::cerr << "ERREUR xatlas::AddMesh pour " << m.id << " : " << xatlas::StringForEnum(addErr) << "\n";
      xatlas::Destroy(atlas);
      return 1;
    }

    xatlas::ChartOptions chartOpts;
    xatlas::PackOptions packOpts;
    packOpts.padding = 4;
    packOpts.resolution = targetRes;
    xatlas::Generate(atlas, chartOpts, packOpts);

    if (atlas->meshCount != 1 || atlas->width == 0 || atlas->height == 0) {
      std::cerr << "ERREUR: atlas xatlas invalide pour " << m.id << "\n";
      xatlas::Destroy(atlas);
      return 1;
    }

    m.lmW = int(atlas->width);
    m.lmH = int(atlas->height);

    const xatlas::Mesh& om = atlas->meshes[0];
    if (om.vertexCount == 0 || om.indexCount == 0 || om.indexCount % 3 != 0) {
      std::cerr << "ERREUR: maillage xatlas vide/invalide pour " << m.id << "\n";
      xatlas::Destroy(atlas);
      return 1;
    }

    m.outPos.resize(om.vertexCount * 3);
    m.outNor.resize(om.vertexCount * 3);
    m.outUv1.resize(om.vertexCount * 2);
    for (uint32_t i = 0; i < om.vertexCount; ++i) {
      const auto& ov = om.vertexArray[i];
      if (ov.xref >= srcVertCount) {
        std::cerr << "ERREUR: xref hors bornes pour " << m.id << "\n";
        xatlas::Destroy(atlas);
        return 1;
      }
      uint32_t src = ov.xref;
      m.outPos[i*3+0] = m.positions[src*3+0];
      m.outPos[i*3+1] = m.positions[src*3+1];
      m.outPos[i*3+2] = m.positions[src*3+2];
      Vec3 sn = normalize({m.normals[src*3+0], m.normals[src*3+1], m.normals[src*3+2]});
      if (!isFiniteVec3(sn)) {
        std::cerr << "ERREUR: normale invalide pour " << m.id << "\n";
        xatlas::Destroy(atlas);
        return 1;
      }
      m.outNor[i*3+0] = sn.x;
      m.outNor[i*3+1] = sn.y;
      m.outNor[i*3+2] = sn.z;
      m.outUv1[i*2+0] = ov.uv[0] / float(m.lmW);
      m.outUv1[i*2+1] = ov.uv[1] / float(m.lmH);
    }

    m.outIdx.assign(om.indexArray, om.indexArray + om.indexCount);
    for (uint32_t idx : m.outIdx) {
      if (idx >= om.vertexCount) {
        std::cerr << "ERREUR: indice xatlas hors bornes pour " << m.id << "\n";
        xatlas::Destroy(atlas);
        return 1;
      }
    }
    xatlas::Destroy(atlas);
  }

  // 2. Construction et vérification de la scène Embree 4
  RTCDevice device = rtcNewDevice(nullptr);
  if (!device) {
    std::cerr << "ERREUR: rtcNewDevice a retourné nullptr\n";
    return 1;
  }
  rtcSetDeviceErrorFunction(device, embreeErrorCallback, nullptr);

  RTCScene rtcScene = rtcNewScene(device);
  if (!rtcScene) {
    std::cerr << "ERREUR: rtcNewScene a retourné nullptr\n";
    rtcReleaseDevice(device);
    return 1;
  }

  for (size_t gi = 0; gi < meshes.size(); ++gi) {
    const auto& m = meshes[gi];
    RTCGeometry geom = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
    if (!geom) {
      std::cerr << "ERREUR: rtcNewGeometry a échoué pour " << m.id << "\n";
      rtcReleaseScene(rtcScene);
      rtcReleaseDevice(device);
      return 1;
    }
    float* vb = static_cast<float*>(rtcSetNewGeometryBuffer(
      geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 3 * sizeof(float), m.outPos.size() / 3));
    uint32_t* ib = static_cast<uint32_t*>(rtcSetNewGeometryBuffer(
      geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3 * sizeof(uint32_t), m.outIdx.size() / 3));
    if (!vb || !ib) {
      std::cerr << "ERREUR: allocation buffer Embree échouée pour " << m.id << "\n";
      rtcReleaseGeometry(geom);
      rtcReleaseScene(rtcScene);
      rtcReleaseDevice(device);
      return 1;
    }
    std::copy(m.outPos.begin(), m.outPos.end(), vb);
    std::copy(m.outIdx.begin(), m.outIdx.end(), ib);
    rtcCommitGeometry(geom);
    rtcAttachGeometryByID(rtcScene, geom, unsigned(gi));
    rtcReleaseGeometry(geom);
  }
  rtcCommitScene(rtcScene);
  if (rtcGetDeviceError(device) != RTC_ERROR_NONE) {
    std::cerr << "ERREUR: rtcCommitScene a échoué.\n";
    rtcReleaseScene(rtcScene);
    rtcReleaseDevice(device);
    return 1;
  }

  // 3. Initialisation explicite et vérifiable d'OIDN
  bool oidnAvailable = false;
  std::string oidnStatus = "not_compiled";
  std::string oidnVersionStr = "none";
#ifdef GEOSCOPE_USE_OIDN
  oidn::DeviceRef oidnDevice = oidn::newDevice();
  oidnDevice.commit();
  const char* oidnInitErr = nullptr;
  if (oidnDevice.getError(oidnInitErr) == oidn::Error::None) {
    oidnAvailable = true;
    oidnStatus = "active";
#ifdef GEOSCOPE_OIDN_VERSION
    oidnVersionStr = GEOSCOPE_OIDN_VERSION;
#else
    oidnVersionStr = "compiled_unknown_version";
#endif
  } else {
    oidnStatus = std::string("init_error: ") + (oidnInitErr ? oidnInitErr : "unknown");
    std::cerr << "[OIDN] " << oidnStatus << "\n";
  }
#endif

  if (requireOidn && !oidnAvailable) {
    std::cerr << "ERREUR: --require-oidn demandé mais OIDN indisponible (" << oidnStatus << ").\n";
    rtcReleaseScene(rtcScene);
    rtcReleaseDevice(device);
    return 1;
  }

  // 4. Rasterisation UV -> trace multi-threadée déterministe -> dilatation -> OIDN -> RGBA16F
  const unsigned numThreads = std::max(1u, std::thread::hardware_concurrency());
  const float PI = 3.14159265359f;
  json manifestMeshes = json::array();
  bool anyOidnApplied = false;

  for (size_t gi = 0; gi < meshes.size(); ++gi) {
    const auto& m = meshes[gi];
    int W = m.lmW, H = m.lmH;
    size_t pixCount = size_t(W) * size_t(H);
    std::vector<Vec3> img(pixCount, Vec3{0, 0, 0});
    std::vector<uint8_t> mask(pixCount, 0);
    std::vector<Vec3> worldPos(pixCount);
    std::vector<Vec3> worldNor(pixCount);

    size_t triCount = m.outIdx.size() / 3;
    for (size_t t = 0; t < triCount; ++t) {
      uint32_t i0 = m.outIdx[t*3+0], i1 = m.outIdx[t*3+1], i2 = m.outIdx[t*3+2];
      float u0 = m.outUv1[i0*2+0] * W, v0 = m.outUv1[i0*2+1] * H;
      float u1 = m.outUv1[i1*2+0] * W, v1 = m.outUv1[i1*2+1] * H;
      float u2 = m.outUv1[i2*2+0] * W, v2 = m.outUv1[i2*2+1] * H;

      int minX = std::max(0, int(std::floor(std::min({u0, u1, u2}))));
      int maxX = std::min(W - 1, int(std::ceil(std::max({u0, u1, u2}))));
      int minY = std::max(0, int(std::floor(std::min({v0, v1, v2}))));
      int maxY = std::min(H - 1, int(std::ceil(std::max({v0, v1, v2}))));

      float denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
      if (std::fabs(denom) < 1e-8f) continue;

      for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
          float px = x + 0.5f, py = y + 0.5f;
          float b0 = ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) / denom;
          float b1 = ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) / denom;
          float b2 = 1.0f - b0 - b1;
          if (b0 < -0.02f || b1 < -0.02f || b2 < -0.02f) continue;

          b0 = std::max(0.0f, b0); b1 = std::max(0.0f, b1); b2 = std::max(0.0f, b2);
          float s = b0 + b1 + b2;
          if (s <= 1e-8f) continue;
          b0 /= s; b1 /= s; b2 /= s;

          size_t idx = size_t(y) * size_t(W) + size_t(x);
          worldPos[idx] = {
            b0*m.outPos[i0*3+0] + b1*m.outPos[i1*3+0] + b2*m.outPos[i2*3+0],
            b0*m.outPos[i0*3+1] + b1*m.outPos[i1*3+1] + b2*m.outPos[i2*3+1],
            b0*m.outPos[i0*3+2] + b1*m.outPos[i1*3+2] + b2*m.outPos[i2*3+2]
          };
          worldNor[idx] = normalize({
            b0*m.outNor[i0*3+0] + b1*m.outNor[i1*3+0] + b2*m.outNor[i2*3+0],
            b0*m.outNor[i0*3+1] + b1*m.outNor[i1*3+1] + b2*m.outNor[i2*3+1],
            b0*m.outNor[i0*3+2] + b1*m.outNor[i1*3+2] + b2*m.outNor[i2*3+2]
          });
          mask[idx] = 1;
        }
      }
    }

    auto traceWorker = [&](unsigned tid) {
      for (int y = int(tid); y < H; y += int(numThreads)) {
        for (int x = 0; x < W; ++x) {
          size_t idx = size_t(y) * size_t(W) + size_t(x);
          if (!mask[idx]) continue;
          std::mt19937 rng(pixelSeed(uint32_t(gi), uint32_t(x), uint32_t(y)));
          Vec3 acc{0, 0, 0};
          for (int si = 0; si < samples; ++si) {
            acc += traceIndirect(rtcScene, meshes, worldPos[idx], worldNor[idx], skyColor, sun, bounces, rng);
          }
          img[idx] = acc * (PI / float(samples));
        }
      }
    };

    if (numThreads <= 1 || H < 8) {
      traceWorker(0);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(numThreads);
      for (unsigned tid = 0; tid < numThreads; ++tid) pool.emplace_back(traceWorker, tid);
      for (auto& th : pool) th.join();
    }

    dilate(img, mask, W, H, dilatePasses);

    bool oidnApplied = false;
#ifdef GEOSCOPE_USE_OIDN
    if (oidnAvailable) {
      std::vector<float> buf(pixCount * 3);
      for (size_t i = 0; i < pixCount; ++i) {
        buf[i*3+0] = img[i].x;
        buf[i*3+1] = img[i].y;
        buf[i*3+2] = img[i].z;
      }
      oidn::FilterRef filter = oidnDevice.newFilter("RTLightmap");
      filter.setImage("color", buf.data(), oidn::Format::Float3, size_t(W), size_t(H));
      filter.setImage("output", buf.data(), oidn::Format::Float3, size_t(W), size_t(H));
      filter.set("hdr", true);
      filter.commit();
      const char* errMsg = nullptr;
      if (oidnDevice.getError(errMsg) != oidn::Error::None) {
        std::cerr << "[OIDN] commit échoué pour " << m.id << " : " << (errMsg ? errMsg : "unknown") << "\n";
        if (requireOidn) {
          rtcReleaseScene(rtcScene);
          rtcReleaseDevice(device);
          return 1;
        }
      } else {
        filter.execute();
        if (oidnDevice.getError(errMsg) != oidn::Error::None) {
          std::cerr << "[OIDN] execute échoué pour " << m.id << " : " << (errMsg ? errMsg : "unknown") << "\n";
          if (requireOidn) {
            rtcReleaseScene(rtcScene);
            rtcReleaseDevice(device);
            return 1;
          }
        } else {
          for (size_t i = 0; i < pixCount; ++i) {
            img[i] = {std::max(0.0f, buf[i*3+0]), std::max(0.0f, buf[i*3+1]), std::max(0.0f, buf[i*3+2])};
          }
          oidnApplied = true;
          anyOidnApplied = true;
        }
      }
    }
#endif

    // Écriture RGBA16F little-endian (ligne y = 0 en premier -> flipY = false dans Three.js)
    std::string lmFile = "mesh_" + m.id + ".bin";
    std::vector<uint16_t> outHalf(pixCount * 4);
    for (size_t i = 0; i < pixCount; ++i) {
      outHalf[i*4+0] = floatToHalf(img[i].x);
      outHalf[i*4+1] = floatToHalf(img[i].y);
      outHalf[i*4+2] = floatToHalf(img[i].z);
      outHalf[i*4+3] = floatToHalf(1.0f);
    }
    if (!writeBinaryFile(outDir / "lightmaps" / lmFile, outHalf.data(), outHalf.size() * sizeof(uint16_t), noOverwrite)) {
      rtcReleaseScene(rtcScene);
      rtcReleaseDevice(device);
      return 1;
    }

    std::string uvFile = "mesh_" + m.id + "_uv.json";
    json uvJson = {
      {"id", m.id},
      {"positions", m.outPos},
      {"normals", m.outNor},
      {"uv1", m.outUv1},
      {"indices", m.outIdx},
      {"width", W},
      {"height", H},
      {"uvConvention", "origin_top_left_row0_first_flipY_false"}
    };
    if (!writeTextFile(outDir / "geometry" / uvFile, uvJson.dump(), noOverwrite)) {
      rtcReleaseScene(rtcScene);
      rtcReleaseDevice(device);
      return 1;
    }

    manifestMeshes.push_back({
      {"id", m.id},
      {"lightmapFile", lmFile},
      {"uvFile", uvFile},
      {"width", W},
      {"height", H},
      {"channels", 4},
      {"format", "RGBA16F"},
      {"endianness", "little-endian"},
      {"colorSpace", "LinearSRGBColorSpace"},
      {"oidnApplied", oidnApplied}
    });
    std::cout << "Baked " << m.id << " (" << W << "x" << H << ", OIDN=" << (oidnApplied ? "oui" : "non") << ")\n";
  }

  rtcReleaseScene(rtcScene);
  rtcReleaseDevice(device);

  json dependencies = {
    {"embree", "4.3.3"},
    {"xatlas", "f700c77"}
  };
  if (anyOidnApplied) {
    dependencies["oidn"] = oidnVersionStr;
  }

  json manifest = {
    {"bakerVersion", "0.3.0-afterlight"},
    {"sceneHash", sceneHash},
    {"lightingSplit", {
      {"baked", "indirect_diffuse_irradiance_only_with_sun_bounce_nee"},
      {"realtimeDirect", "DirectionalLight_sun_with_shadows"},
      {"realtimeSpecular", "PMREM_getIBLRadiance"}
    }},
    {"colorConvention", "irradiance_linear_no_pi_factor_r188"},
    {"uvConvention", "origin_top_left_row0_first_flipY_false"},
    {"lightMapIntensity", 0.78},
    {"lightMapChannel", 1},
    {"uvAttribute", "uv1"},
    {"oidnStatus", oidnStatus},
    {"oidnUsed", anyOidnApplied},
    {"bakeParams", {
      {"samples", samples},
      {"bounces", bounces},
      {"dilatePasses", dilatePasses}
    }},
    {"dependencies", dependencies},
    {"meshes", manifestMeshes}
  };
  if (!writeTextFile(outDir / "manifest.json", manifest.dump(2), noOverwrite)) {
    return 1;
  }
  std::cout << "Terminé (" << numThreads << " threads) : " << (outDir / "manifest.json") << "\n";
  return 0;
}
