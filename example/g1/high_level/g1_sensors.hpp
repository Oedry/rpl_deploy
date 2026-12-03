// g1_sensors.hpp
// Étape 1 du projet : réception du nuage de points Livox Mid360 et de l'IMU
// du G1 via DDS (unitree_sdk2), + export au format PCD.
//
// Topics (noms DDS, préfixe "rt/" inclus) :
//   nuage de points : rt/utlidar/cloud_livox_mid360   (sensor_msgs/PointCloud2)
//   IMU             : rt/utlidar/imu_livox_mid360     (sensor_msgs/Imu)
//
// Header-only, aucune dépendance en dehors du SDK. Les callbacks DDS ne font
// que convertir + copier sous mutex : la boucle de contrôle n'est jamais
// bloquée par la réception capteurs.
//
// Utilisation (ChannelFactory::Instance()->Init(...) doit déjà avoir été fait) :
//   g1s::LidarImuReceiver rx;           // topics par défaut
//   rx.Start();
//   g1s::CloudFrame cloud;
//   if (rx.GetRecentCloud(10, cloud)) g1s::SavePcd("scan.pcd", cloud);

#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unitree/idl/ros2/Imu_.hpp>
#include <unitree/idl/ros2/PointCloud2_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace g1s {

inline constexpr const char *kDefaultCloudTopic = "rt/utlidar/cloud_livox_mid360";
inline constexpr const char *kDefaultImuTopic = "rt/utlidar/imu_livox_mid360";

struct PointXYZI {
  float x, y, z, intensity;
};

struct CloudFrame {
  uint64_t seq = 0;          // numéro de réception (local)
  double stamp = 0.0;        // header.stamp en secondes
  std::string frame_id;      // header.frame_id
  std::vector<PointXYZI> pts;
};

struct ImuSample {
  uint64_t seq = 0;
  double stamp = 0.0;
  double quat[4] = {0, 0, 0, 1};  // x, y, z, w
  double gyro[3] = {0, 0, 0};     // rad/s
  double acc[3] = {0, 0, 0};      // m/s^2
};

// ---------------------------------------------------------------------------
// Conversion PointCloud2 -> vecteur de points (lecture générique via fields[])
// ---------------------------------------------------------------------------
namespace detail {

// sensor_msgs/PointField datatypes
enum : uint8_t {
  INT8 = 1, UINT8 = 2, INT16 = 3, UINT16 = 4,
  INT32 = 5, UINT32 = 6, FLOAT32 = 7, FLOAT64 = 8
};

struct FieldRef {
  bool valid = false;
  uint32_t offset = 0;
  uint8_t type = 0;
};

inline double ReadScalar(const uint8_t *p, uint8_t type) {
  switch (type) {
    case INT8:    { int8_t v;   std::memcpy(&v, p, 1); return v; }
    case UINT8:   { uint8_t v;  std::memcpy(&v, p, 1); return v; }
    case INT16:   { int16_t v;  std::memcpy(&v, p, 2); return v; }
    case UINT16:  { uint16_t v; std::memcpy(&v, p, 2); return v; }
    case INT32:   { int32_t v;  std::memcpy(&v, p, 4); return v; }
    case UINT32:  { uint32_t v; std::memcpy(&v, p, 4); return v; }
    case FLOAT32: { float v;    std::memcpy(&v, p, 4); return v; }
    case FLOAT64: { double v;   std::memcpy(&v, p, 8); return v; }
    default: return 0.0;
  }
}

inline uint32_t TypeSize(uint8_t type) {
  switch (type) {
    case INT8: case UINT8: return 1;
    case INT16: case UINT16: return 2;
    case INT32: case UINT32: case FLOAT32: return 4;
    case FLOAT64: return 8;
    default: return 0;
  }
}

}  // namespace detail

inline double StampToSec(const std_msgs::msg::dds_::Header_ &h) {
  return static_cast<double>(h.stamp().sec()) +
         static_cast<double>(h.stamp().nanosec()) * 1e-9;
}

// Convertit un PointCloud2 en CloudFrame. Les points non finis sont ignorés.
// Retourne false si x/y/z sont absents ou si le message est incohérent.
inline bool ConvertCloud(const sensor_msgs::msg::dds_::PointCloud2_ &msg,
                         CloudFrame &out) {
  using namespace detail;
  FieldRef fx, fy, fz, fi;
  for (const auto &f : msg.fields()) {
    FieldRef r{true, f.offset(), f.datatype()};
    if (TypeSize(r.type) == 0) continue;
    if (f.name() == "x") fx = r;
    else if (f.name() == "y") fy = r;
    else if (f.name() == "z") fz = r;
    else if (f.name() == "intensity" || f.name() == "reflectivity") fi = r;
  }
  if (!fx.valid || !fy.valid || !fz.valid) return false;

  const uint32_t step = msg.point_step();
  const size_t n = static_cast<size_t>(msg.width()) * msg.height();
  const auto &d = msg.data();
  if (step == 0 || n == 0 || d.size() < n * step) return false;
  if (msg.is_bigendian()) return false;  // le Mid360 est little-endian

  out.stamp = StampToSec(msg.header());
  out.frame_id = msg.header().frame_id();
  out.pts.clear();
  out.pts.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const uint8_t *p = d.data() + i * step;
    PointXYZI pt;
    pt.x = static_cast<float>(ReadScalar(p + fx.offset, fx.type));
    pt.y = static_cast<float>(ReadScalar(p + fy.offset, fy.type));
    pt.z = static_cast<float>(ReadScalar(p + fz.offset, fz.type));
    pt.intensity =
        fi.valid ? static_cast<float>(ReadScalar(p + fi.offset, fi.type)) : 0.f;
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
      continue;
    out.pts.push_back(pt);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Récepteur lidar + IMU
// ---------------------------------------------------------------------------
class LidarImuReceiver {
 public:
  explicit LidarImuReceiver(std::string cloud_topic = kDefaultCloudTopic,
                            std::string imu_topic = kDefaultImuTopic,
                            size_t max_frames = 50)
      : cloud_topic_(std::move(cloud_topic)),
        imu_topic_(std::move(imu_topic)),
        max_frames_(max_frames) {}

  void Start() {
    cloud_sub_.reset(
        new unitree::robot::ChannelSubscriber<
            sensor_msgs::msg::dds_::PointCloud2_>(cloud_topic_));
    cloud_sub_->InitChannel(
        [this](const void *m) {
          OnCloud(*static_cast<const sensor_msgs::msg::dds_::PointCloud2_ *>(m));
        },
        1);  // queue de 1 : on ne garde que le plus récent si on est en retard

    imu_sub_.reset(
        new unitree::robot::ChannelSubscriber<sensor_msgs::msg::dds_::Imu_>(
            imu_topic_));
    imu_sub_->InitChannel(
        [this](const void *m) {
          OnImu(*static_cast<const sensor_msgs::msg::dds_::Imu_ *>(m));
        },
        1);
  }

  // Dernier nuage reçu. false si rien reçu.
  bool GetLatestCloud(CloudFrame &out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (frames_.empty()) return false;
    out = frames_.back();
    return true;
  }

  // Fusionne les n derniers nuages (plus dense qu'un seul message).
  // Les points restent exprimés dans le repère du lidar (pas de
  // compensation du mouvement du robot à ce stade).
  bool GetRecentCloud(size_t n, CloudFrame &out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (frames_.empty()) return false;
    if (n > frames_.size()) n = frames_.size();
    out = CloudFrame();
    out.seq = frames_.back().seq;
    out.stamp = frames_.back().stamp;
    out.frame_id = frames_.back().frame_id;
    size_t total = 0;
    for (size_t i = frames_.size() - n; i < frames_.size(); ++i)
      total += frames_[i].pts.size();
    out.pts.reserve(total);
    for (size_t i = frames_.size() - n; i < frames_.size(); ++i)
      out.pts.insert(out.pts.end(), frames_[i].pts.begin(), frames_[i].pts.end());
    return true;
  }

  bool GetLatestImu(ImuSample &out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (imu_count_ == 0) return false;
    out = imu_;
    return true;
  }

  uint64_t CloudCount() const { std::lock_guard<std::mutex> lk(mtx_); return cloud_count_; }
  uint64_t ImuCount() const { std::lock_guard<std::mutex> lk(mtx_); return imu_count_; }
  size_t BufferedFrames() const { std::lock_guard<std::mutex> lk(mtx_); return frames_.size(); }

  // Attend jusqu'à timeout_s qu'au moins n_frames nuages soient reçus.
  bool WaitForClouds(size_t n_frames, double timeout_s) const {
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
               .count() < timeout_s) {
      if (BufferedFrames() >= n_frames) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return BufferedFrames() >= n_frames;
  }

  const std::string &cloud_topic() const { return cloud_topic_; }
  const std::string &imu_topic() const { return imu_topic_; }

 private:
  void OnCloud(const sensor_msgs::msg::dds_::PointCloud2_ &msg) {
    CloudFrame f;
    if (!ConvertCloud(msg, f)) {
      std::lock_guard<std::mutex> lk(mtx_);
      ++cloud_errors_;
      return;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    f.seq = ++cloud_count_;
    frames_.push_back(std::move(f));
    while (frames_.size() > max_frames_) frames_.pop_front();
  }

  void OnImu(const sensor_msgs::msg::dds_::Imu_ &msg) {
    ImuSample s;
    s.stamp = StampToSec(msg.header());
    s.quat[0] = msg.orientation().x();
    s.quat[1] = msg.orientation().y();
    s.quat[2] = msg.orientation().z();
    s.quat[3] = msg.orientation().w();
    s.gyro[0] = msg.angular_velocity().x();
    s.gyro[1] = msg.angular_velocity().y();
    s.gyro[2] = msg.angular_velocity().z();
    s.acc[0] = msg.linear_acceleration().x();
    s.acc[1] = msg.linear_acceleration().y();
    s.acc[2] = msg.linear_acceleration().z();
    std::lock_guard<std::mutex> lk(mtx_);
    s.seq = ++imu_count_;
    imu_ = s;
  }

  std::string cloud_topic_, imu_topic_;
  size_t max_frames_;
  mutable std::mutex mtx_;
  std::deque<CloudFrame> frames_;
  ImuSample imu_;
  uint64_t cloud_count_ = 0, imu_count_ = 0, cloud_errors_ = 0;
  std::shared_ptr<unitree::robot::ChannelSubscriber<
      sensor_msgs::msg::dds_::PointCloud2_>> cloud_sub_;
  std::shared_ptr<unitree::robot::ChannelSubscriber<sensor_msgs::msg::dds_::Imu_>>
      imu_sub_;
};

// ---------------------------------------------------------------------------
// Export PCD v0.7 (binaire par défaut ; ASCII si binary=false)
// Champs : x y z intensity (float32)
// ---------------------------------------------------------------------------
inline bool SavePcd(const std::string &path, const CloudFrame &c,
                    bool binary = true) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  const size_t n = c.pts.size();
  f << "# .PCD v0.7 - Point Cloud Data file format\n"
    << "VERSION 0.7\n"
    << "FIELDS x y z intensity\n"
    << "SIZE 4 4 4 4\n"
    << "TYPE F F F F\n"
    << "COUNT 1 1 1 1\n"
    << "WIDTH " << n << "\n"
    << "HEIGHT 1\n"
    << "VIEWPOINT 0 0 0 1 0 0 0\n"
    << "POINTS " << n << "\n"
    << "DATA " << (binary ? "binary" : "ascii") << "\n";
  if (binary) {
    f.write(reinterpret_cast<const char *>(c.pts.data()),
            static_cast<std::streamsize>(n * sizeof(PointXYZI)));
  } else {
    char line[128];
    for (const auto &p : c.pts) {
      std::snprintf(line, sizeof(line), "%.5f %.5f %.5f %.3f\n", p.x, p.y, p.z,
                    p.intensity);
      f << line;
    }
  }
  return static_cast<bool>(f);
}

}  // namespace g1s