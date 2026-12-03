#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <thread>

#include <unitree/robot/g1/loco/g1_loco_api.hpp>
#include <unitree/robot/g1/loco/g1_loco_client.hpp>

#include "g1_sensors.hpp"

std::vector<float> stringToFloatVector(const std::string &str) {
  std::vector<float> result;
  std::stringstream ss(str);
  float num;
  while (ss >> num) {
    result.push_back(num);
    // ignore any trailing whitespace
    ss.ignore();
  }
  return result;
}

int main(int argc, char const *argv[]) {
  std::map<std::string, std::string> args = {
      {"network_interface", "enx9cbf0d0140ef"}};

  std::map<std::string, std::string> values;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.substr(0, 2) == "--") {
      size_t pos = arg.find("=");
      std::string key, value;
      if (pos != std::string::npos) {
        key = arg.substr(2, pos - 2);
        value = arg.substr(pos + 1);

        if (value.front() == '"' && value.back() == '"') {
          value = value.substr(1, value.length() - 2);
        }
      } else {
        key = arg.substr(2);
        value = "";
      }
      if (args.find(key) != args.end()) {
        args[key] = value;
      } else {
        args.insert({{key, value}});
      }
    }
  }

  unitree::robot::ChannelFactory::Instance()->Init(0,
                                                   args["network_interface"]);

  unitree::robot::g1::LocoClient client;

  client.Init();
  client.SetTimeout(10.f);

  for (const auto &arg_pair : args) {
    std::cout << "Processing command: [" << arg_pair.first << "] with param: ["
              << arg_pair.second << "] ..." << std::endl;
    // Clés qui ne sont que des paramètres des commandes capteurs
    if (arg_pair.first == "network_interface" ||
        arg_pair.first == "pcd_frames" || arg_pair.first == "cloud_topic" ||
        arg_pair.first == "imu_topic" || arg_pair.first == "sensor_timeout") {
      continue;
    }

    // --- Capteurs (étape 1) -------------------------------------------------
    //   --save_pcd=scan.pcd [--pcd_frames=10] [--cloud_topic=...]
    //   --print_imu=5        (affiche 5 échantillons IMU)
    //   --lidar_info         (état de réception lidar + IMU pendant 2 s)
    if (arg_pair.first == "save_pcd" || arg_pair.first == "print_imu" ||
        arg_pair.first == "lidar_info") {
      auto opt = [&](const std::string &k, const std::string &def) {
        return args.count(k) ? args[k] : def;
      };
      g1s::LidarImuReceiver rx(opt("cloud_topic", g1s::kDefaultCloudTopic),
                               opt("imu_topic", g1s::kDefaultImuTopic));
      rx.Start();
      const double timeout = std::stod(opt("sensor_timeout", "5"));

      if (arg_pair.first == "save_pcd") {
        size_t n = (size_t)std::max(1, std::stoi(opt("pcd_frames", "10")));
        if (!rx.WaitForClouds(n, timeout)) {
          std::cerr << "Timeout : " << rx.BufferedFrames() << "/" << n
                    << " frames reçues sur " << rx.cloud_topic() << std::endl;
          if (rx.BufferedFrames() == 0) return 1;
        }
        g1s::CloudFrame cloud;
        rx.GetRecentCloud(n, cloud);
        if (!g1s::SavePcd(arg_pair.second, cloud)) {
          std::cerr << "Echec écriture " << arg_pair.second << std::endl;
          return 1;
        }
        std::cout << "PCD sauvegardé : " << arg_pair.second << " ("
                  << cloud.pts.size() << " points, frame_id=" << cloud.frame_id
                  << ")" << std::endl;
      } else if (arg_pair.first == "print_imu") {
        int count = arg_pair.second.empty() ? 5 : std::stoi(arg_pair.second);
        uint64_t last = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (count > 0 &&
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                       .count() < timeout) {
          g1s::ImuSample s;
          if (rx.GetLatestImu(s) && s.seq != last) {
            last = s.seq;
            std::printf("imu t=%.3f gyro=(%.3f %.3f %.3f) acc=(%.2f %.2f %.2f)\n",
                        s.stamp, s.gyro[0], s.gyro[1], s.gyro[2], s.acc[0],
                        s.acc[1], s.acc[2]);
            --count;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (count > 0) std::cerr << "Timeout : pas assez de données IMU" << std::endl;
      } else {  // lidar_info
        std::this_thread::sleep_for(std::chrono::seconds(2));
        std::cout << "lidar : " << rx.CloudCount() << " msgs / 2 s sur "
                  << rx.cloud_topic() << "\nimu   : " << rx.ImuCount()
                  << " msgs / 2 s sur " << rx.imu_topic() << std::endl;
        g1s::CloudFrame c;
        if (rx.GetLatestCloud(c))
          std::cout << "dernier nuage : " << c.pts.size()
                    << " points, frame_id=" << c.frame_id << std::endl;
      }
      std::cout << "Done!" << std::endl;
      continue;
    }

    if (arg_pair.first == "get_fsm_id") {
      int fsm_id;
      client.GetFsmId(fsm_id);
      std::cout << "current fsm_id: " << fsm_id << std::endl;
    }

    if (arg_pair.first == "get_fsm_mode") {
      int fsm_mode;
      client.GetFsmMode(fsm_mode);
      std::cout << "current fsm_mode: " << fsm_mode << std::endl;
    }

    if (arg_pair.first == "get_balance_mode") {
      int balance_mode;
      client.GetBalanceMode(balance_mode);
      std::cout << "current balance_mode: " << balance_mode << std::endl;
    }

    if (arg_pair.first == "get_swing_height") {
      float swing_height;
      client.GetSwingHeight(swing_height);
      std::cout << "current swing_height: " << swing_height << std::endl;
    }

    if (arg_pair.first == "get_stand_height") {
      float stand_height;
      client.GetStandHeight(stand_height);
      std::cout << "current stand_height: " << stand_height << std::endl;
    }

    if (arg_pair.first == "get_phase") {
      std::vector<float> phase;
      client.GetPhase(phase);
      std::cout << "current phase: (";
      for (const auto &p : phase) {
        std::cout << p << ", ";
      }
      std::cout << ")" << std::endl;
    }

    if (arg_pair.first == "set_fsm_id") {
      int fsm_id = std::stoi(arg_pair.second);
      client.SetFsmId(fsm_id);
      std::cout << "set fsm_id to " << fsm_id << std::endl;
    }

    if (arg_pair.first == "set_balance_mode") {
      int balance_mode = std::stoi(arg_pair.second);
      client.SetBalanceMode(balance_mode);
      std::cout << "set balance_mode to " << balance_mode << std::endl;
    }

    if (arg_pair.first == "set_swing_height") {
      float swing_height = std::stof(arg_pair.second);
      client.SetSwingHeight(swing_height);
      std::cout << "set swing_height to " << swing_height << std::endl;
    }

    if (arg_pair.first == "set_stand_height") {
      float stand_height = std::stof(arg_pair.second);
      client.SetStandHeight(stand_height);
      std::cout << "set stand_height to " << stand_height << std::endl;
    }

    if (arg_pair.first == "set_velocity") {
      std::vector<float> param = stringToFloatVector(arg_pair.second);
      auto param_size = param.size();
      float vx, vy, omega, duration;
      if (param_size == 3) {
        vx = param.at(0);
        vy = param.at(1);
        omega = param.at(2);
        duration = 1.f;
      } else if (param_size == 4) {
        vx = param.at(0);
        vy = param.at(1);
        omega = param.at(2);
        duration = param.at(3);
      } else {
        std::cerr << "Invalid param size for method SetVelocity: " << param_size
                  << std::endl;
        return 1;
      }

      client.SetVelocity(vx, vy, omega, duration);
      std::cout << "set velocity to " << arg_pair.second << std::endl;
    }

    if (arg_pair.first == "damp") {
      client.Damp();
    }

    if (arg_pair.first == "start") {
      client.Start();
    }

    if (arg_pair.first == "squat") {
      client.Squat();
    }

    if (arg_pair.first == "sit") {
      client.Sit();
    }

    if (arg_pair.first == "stand_up") {
      client.StandUp();
    }

    if (arg_pair.first == "zero_torque") {
      client.ZeroTorque();
    }

    if (arg_pair.first == "stop_move") {
      client.StopMove();
    }

    if (arg_pair.first == "high_stand") {
      client.HighStand();
    }

    if (arg_pair.first == "low_stand") {
      client.LowStand();
    }

    if (arg_pair.first == "balance_stand") {
      client.BalanceStand();
    }

    if (arg_pair.first == "continous_gait") {
      bool flag;
      if (arg_pair.second == "true") {
        flag = true;
      } else if (arg_pair.second == "false") {
        flag = false;
      } else {
        std::cerr << "invalid argument: " << arg_pair.second << std::endl;
        return 1;
      }
      client.ContinuousGait(flag);
    }

    if (arg_pair.first == "switch_move_mode") {
      bool flag;
      if (arg_pair.second == "true") {
        flag = true;
      } else if (arg_pair.second == "false") {
        flag = false;
      } else {
        std::cerr << "invalid argument: " << arg_pair.second << std::endl;
        return 1;
      }
      client.SwitchMoveMode(flag);
    }

    if (arg_pair.first == "move") {
      std::vector<float> param = stringToFloatVector(arg_pair.second);
      auto param_size = param.size();
      float vx, vy, omega;
      if (param_size == 3) {
        vx = param.at(0);
        vy = param.at(1);
        omega = param.at(2);
      } else {
        std::cerr << "Invalid param size for method SetVelocity: " << param_size
                  << std::endl;
        return 1;
      }
      client.Move(vx, vy, omega);
    }

    if (arg_pair.first == "set_task_id") {
      int task_id = std::stoi(arg_pair.second);
      client.SetTaskId(task_id);
      std::cout << "set task_id to " << task_id << std::endl;
    }

    if (arg_pair.first == "shake_hand") {
      client.ShakeHand(0);
      std::cout << "Shake hand starts! Waiting for 10 s for ending"
                << std::endl;
      std::this_thread::sleep_for(std::chrono::seconds(10));
      std::cout << "Shake hand ends!" << std::endl;
      client.ShakeHand(1);
    }

    if (arg_pair.first == "wave_hand") {
      client.WaveHand();
      std::cout << "wave hand" << std::endl;
    }

    if (arg_pair.first == "wave_hand_with_turn") {
      client.WaveHand(true);
      std::cout << "wave hand with turn" << std::endl;
    }

    if (arg_pair.first == "set_speed_mode") {
      client.SetSpeedMode(std::stoi(arg_pair.second));
      std::cout << "set speed mode" << std::endl;
    }

    if (arg_pair.first == "get_mimic_motion") {
      std::string data;
      client.GetMimicMotion(data);
      std::cout << "Mimic motion: " << data << std::endl;
    }

    std::cout << "Done!" << std::endl;
  }

  return 0;
}