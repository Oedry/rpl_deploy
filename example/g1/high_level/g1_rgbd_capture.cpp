// g1_rgbd_capture.cpp
// Étape 1 (caméra) : capture RGB + profondeur alignée de la RealSense D435i
// de la tête du G1, via librealsense2.
//
// IMPORTANT : la D435i est branchée en USB sur le PC2 (Jetson Orin) du robot
// et n'est PAS exposée par un topic DDS dans unitree_sdk2. Ce programme doit
// donc tourner SUR LE PC2 (ou sur une machine où la caméra est branchée).
// Prérequis : librealsense2 (apt: librealsense2-dev ou build Jetson).
//
// Sorties dans --out_dir (défaut ./rgbd) pour chaque capture :
//   <prefix>_color.ppm   RGB 8 bits (P6)
//   <prefix>_depth.pgm   profondeur 16 bits alignée sur la couleur (P5),
//                        valeur * depth_scale = mètres (0 = pas de mesure)
//   <prefix>_info.txt    intrinsèques couleur + depth_scale
//
// Usage :
//   g1_rgbd_capture [--out_dir=./rgbd] [--count=1] [--width=640] [--height=480]
//                   [--fps=30] [--interval_ms=500]

#include <librealsense2/rs.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

static bool SaveColorPpm(const std::string &path, const uint8_t *rgb, int w, int h) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << "P6\n" << w << " " << h << "\n255\n";
  f.write(reinterpret_cast<const char *>(rgb), (std::streamsize)w * h * 3);
  return (bool)f;
}

// PGM 16 bits : par convention les échantillons sont en big-endian.
static bool SaveDepthPgm(const std::string &path, const uint16_t *z, int w, int h) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << "P5\n" << w << " " << h << "\n65535\n";
  std::vector<uint8_t> buf((size_t)w * h * 2);
  for (size_t i = 0; i < (size_t)w * h; ++i) {
    buf[2 * i] = uint8_t(z[i] >> 8);
    buf[2 * i + 1] = uint8_t(z[i] & 0xFF);
  }
  f.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize)buf.size());
  return (bool)f;
}

int main(int argc, char const *argv[]) {
  std::map<std::string, std::string> args = {
      {"out_dir", "./rgbd"}, {"count", "1"},        {"width", "640"},
      {"height", "480"},     {"fps", "30"},         {"interval_ms", "500"}};
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    size_t pos = a.find('=');
    if (a.substr(0, 2) == "--" && pos != std::string::npos)
      args[a.substr(2, pos - 2)] = a.substr(pos + 1);
  }
  const int W = std::atoi(args["width"].c_str());
  const int H = std::atoi(args["height"].c_str());
  const int FPS = std::atoi(args["fps"].c_str());
  const int count = std::atoi(args["count"].c_str());
  const int interval_ms = std::atoi(args["interval_ms"].c_str());
  std::filesystem::create_directories(args["out_dir"]);

  try {
    rs2::pipeline pipe;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_COLOR, W, H, RS2_FORMAT_RGB8, FPS);
    cfg.enable_stream(RS2_STREAM_DEPTH, W, H, RS2_FORMAT_Z16, FPS);
    rs2::pipeline_profile profile = pipe.start(cfg);

    const float depth_scale =
        profile.get_device().first<rs2::depth_sensor>().get_depth_scale();
    rs2::align align_to_color(RS2_STREAM_COLOR);

    std::cout << "Caméra : "
              << profile.get_device().get_info(RS2_CAMERA_INFO_NAME)
              << " | depth_scale=" << depth_scale << " m/unité" << std::endl;

    // Laisse l'auto-exposition se stabiliser
    for (int i = 0; i < 30; ++i) pipe.wait_for_frames();

    for (int k = 0; k < count; ++k) {
      rs2::frameset fs = align_to_color.process(pipe.wait_for_frames());
      rs2::video_frame color = fs.get_color_frame();
      rs2::depth_frame depth = fs.get_depth_frame();
      if (!color || !depth) { std::cerr << "frame incomplète, on saute\n"; --k; continue; }

      char prefix[64];
      std::snprintf(prefix, sizeof(prefix), "%s/rgbd_%04d",
                    args["out_dir"].c_str(), k);
      const int cw = color.get_width(), ch = color.get_height();
      bool ok = SaveColorPpm(std::string(prefix) + "_color.ppm",
                             (const uint8_t *)color.get_data(), cw, ch) &&
                SaveDepthPgm(std::string(prefix) + "_depth.pgm",
                             (const uint16_t *)depth.get_data(), depth.get_width(),
                             depth.get_height());

      rs2_intrinsics in = color.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
      std::ofstream info(std::string(prefix) + "_info.txt");
      info << "width " << in.width << "\nheight " << in.height
           << "\nfx " << in.fx << "\nfy " << in.fy << "\ncx " << in.ppx
           << "\ncy " << in.ppy << "\ndepth_scale " << depth_scale
           << "\ntimestamp_ms " << color.get_timestamp() << "\n";

      // Distance au centre : vérification rapide que la profondeur est sensée
      float dc = depth.get_distance(depth.get_width() / 2, depth.get_height() / 2);
      std::printf("[%d/%d] %s_{color,depth,info} %s | distance centre = %.2f m\n",
                  k + 1, count, prefix, ok ? "OK" : "ECHEC", dc);
      if (k + 1 < count)
        std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
    }
    pipe.stop();
  } catch (const rs2::error &e) {
    std::cerr << "Erreur RealSense " << e.get_failed_function() << "("
              << e.get_failed_args() << ") : " << e.what() << std::endl;
    return 1;
  }
  return 0;
}