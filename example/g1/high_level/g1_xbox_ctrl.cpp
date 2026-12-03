// g1_xbox_ctrl.cpp
// Contrôle haut niveau du Unitree G1 avec une manette Xbox, via LocoClient (unitree_sdk2).
// Basé sur l'exemple officiel example/g1/high_level/g1_loco_client_example.cpp.
// Lecture manette : API joystick Linux (/dev/input/js0). Aucune dépendance externe.
// Volontairement sans Damp() : Ctrl+C ou bouton Xbox => StopMove() puis sortie.
//
// Installation :
//   1. Copier ce fichier dans  ~/unitree_sdk2/example/g1/high_level/
//   2. Ajouter dans ~/unitree_sdk2/example/g1/CMakeLists.txt :
//        add_executable(g1_xbox_ctrl high_level/g1_xbox_ctrl.cpp)
//        target_link_libraries(g1_xbox_ctrl unitree_sdk2)
//   3. cd ~/unitree_sdk2/build && make g1_xbox_ctrl
//   4. sudo apt install joystick   (pour jstest, vérifier la manette)
//
// Manette (driver xpad USB/Bluetooth ; verifier avec `jstest /dev/input/js0`) :
//   Stick gauche      : avancer/reculer (vx) + latéral (vy)
//   Stick droit (X)   : rotation (vyaw)
//   A                 : Start + BalanceStand (prêt à marcher)
//   B                 : StopMove
//   X / Y             : LowStand / HighStand
//   Start (menu)      : BalanceStand
//   Back              : Sit
//   RB                : Squat
//   LB                : sauvegarder un PCD du lidar (N dernières frames fusionnées)
//   L3 (clic stick G) : afficher l'état des capteurs (lidar / IMU)
//   Bouton Xbox       : quitter (StopMove puis exit)
//
// Options (--cle=valeur) :
//   --network_interface=enx9cbf0d0140ef   --js_device=/dev/input/js0
//   --cloud_topic=rt/utlidar/cloud_livox_mid360
//   --imu_topic=rt/utlidar/imu_livox_mid360
//   --pcd_dir=./pcd            dossier de sortie des PCD
//   --pcd_frames=10            nb de frames lidar fusionnées par PCD
//   --no_sensors=1             désactive la réception lidar/IMU

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <linux/joystick.h>

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <thread>

#include <unitree/robot/g1/loco/g1_loco_api.hpp>
#include <unitree/robot/g1/loco/g1_loco_client.hpp>

#include "g1_sensors.hpp"

// ---------------------------------------------------------------------------
// Paramètres à ajuster
// ---------------------------------------------------------------------------
static const float kDeadzone = 0.15f;  // zone morte des sticks
static const float kMaxVx    = 0.6f;   // m/s   (avant/arrière)
static const float kMaxVy    = 0.4f;   // m/s   (latéral)
static const float kMaxVyaw  = 1.0f;   // rad/s (rotation)
static const float kEps      = 0.02f;  // seuil de renvoi de commande
static const int   kResendMs = 500;    // renvoi Move() pendant un appui long

// Boutons / axes manette Xbox (driver xpad standard)
// Préfixe XB_ obligatoire : BTN_A, BTN_B, BTN_X... sont déjà des macros
// de <linux/input.h> (inclus par joystick.h).
enum XboxButton {
  XB_A = 0, XB_B = 1, XB_X = 2, XB_Y = 3,
  XB_LB = 4, XB_RB = 5, XB_BACK = 6, XB_START = 7,
  XB_GUIDE = 8, XB_L3 = 9, XB_R3 = 10
};
enum XboxAxis {
  AX_LSX = 0, AX_LSY = 1, AX_LT = 2, AX_RSX = 3, AX_RSY = 4, AX_RT = 5
};

static volatile sig_atomic_t g_exit = 0;
static void OnSigint(int) { g_exit = 1; }

static float ApplyDeadzone(float v) {
  if (std::fabs(v) < kDeadzone) return 0.0f;
  float s = (std::fabs(v) - kDeadzone) / (1.0f - kDeadzone);
  return (v < 0.0f ? -1.0f : 1.0f) * s;
}

static int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int main(int argc, char const *argv[]) {
  // --- Parsing des arguments (même style que l'exemple officiel) ---
  std::map<std::string, std::string> args = {
      {"network_interface", "enx9cbf0d0140ef"},
      {"js_device", "/dev/input/js0"},
      {"cloud_topic", g1s::kDefaultCloudTopic},
      {"imu_topic", g1s::kDefaultImuTopic},
      {"pcd_dir", "./pcd"},
      {"pcd_frames", "10"},
      {"no_sensors", "0"}};
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.substr(0, 2) == "--") {
      size_t pos = arg.find("=");
      if (pos != std::string::npos) {
        std::string key = arg.substr(2, pos - 2);
        std::string value = arg.substr(pos + 1);
        if (!value.empty() && value.front() == '"' && value.back() == '"') {
          value = value.substr(1, value.length() - 2);
        }
        if (args.count(key)) {
          args[key] = value;
        } else {
          args[key] = value;
        }
      }
    }
  }

  // --- Ouverture de la manette ---
  int js_fd = open(args["js_device"].c_str(), O_RDONLY | O_NONBLOCK);
  if (js_fd < 0) {
    std::fprintf(stderr,
                  "Impossible d'ouvrir %s. Branche la manette puis vérifie avec:\n"
                  "  cat /proc/bus/input/devices | grep -A4 -i xbox\n"
                  "  jstest /dev/input/js0\n",
                  args["js_device"].c_str());
    return 1;
  }

  // --- Initialisation DDS + client loco (comme l'exemple officiel) ---
  unitree::robot::ChannelFactory::Instance()->Init(0,
                                                   args["network_interface"]);
  unitree::robot::g1::LocoClient client;
  client.Init();
  client.SetTimeout(10.f);

  // --- Capteurs : lidar Mid360 + IMU (réception passive, thread DDS) ---
  std::unique_ptr<g1s::LidarImuReceiver> sensors;
  const size_t pcd_frames = (size_t)std::max(1, std::atoi(args["pcd_frames"].c_str()));
  if (args["no_sensors"] != "1") {
    try {
      sensors.reset(new g1s::LidarImuReceiver(args["cloud_topic"],
                                              args["imu_topic"],
                                              std::max<size_t>(50, pcd_frames)));
      sensors->Start();
      std::filesystem::create_directories(args["pcd_dir"]);
      std::printf("Capteurs : %s | %s | PCD -> %s (%zu frames)\n",
                  args["cloud_topic"].c_str(), args["imu_topic"].c_str(),
                  args["pcd_dir"].c_str(), pcd_frames);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "Capteurs indisponibles (%s) : contrôle seul.\n",
                   e.what());
      sensors.reset();
    }
  }

  int fsm_id = -1;
  client.GetFsmId(fsm_id);
  std::printf("Manette : %s | interface : %s | fsm_id robot : %d\n",
              args["js_device"].c_str(), args["network_interface"].c_str(),
              fsm_id);
  std::printf("A=Start+Debout  B=Stop  X/Y=Low/HighStand  Start=BalanceStand"
              "  Back=Sit  RB=Squat  LB=Save PCD  L3=Etat capteurs"
              "  Bouton Xbox=quitter\n");

  std::signal(SIGINT, OnSigint);

  // --- État manette ---
  float axes[8] = {0};   // normalisé [-1, 1]
  bool buttons[16] = {false};
  float lastVx = 0, lastVy = 0, lastVyaw = 0;
  bool moving = false;
  int64_t lastCmdMs = NowMs();

  while (!g_exit) {
    // Attente d'événements manette (max 20 ms)
    struct pollfd pfd = {js_fd, POLLIN, 0};
    poll(&pfd, 1, 20);

    // Drain de tous les événements en attente
    struct js_event ev;
    while (read(js_fd, &ev, sizeof(ev)) == (ssize_t)sizeof(ev)) {
      if (ev.type & JS_EVENT_BUTTON && ev.number < 16) {
        bool pressed = (ev.value == 1);
        bool was = buttons[ev.number];
        buttons[ev.number] = pressed;
        if (!pressed || was) continue;  // uniquement les fronts montants

        switch (ev.number) {
          case XB_A:  // prêt à marcher
            std::printf("[A] Start\n");
            client.Start();
            std::this_thread::sleep_for(std::chrono::seconds(1));
            client.BalanceStand();
            break;
          case XB_B:
            std::printf("[B] StopMove\n");
            client.StopMove();
            moving = false;
            lastVx = lastVy = lastVyaw = 0;
            break;
          case XB_X:
            std::printf("[X] LowStand\n");
            client.LowStand();
            break;
          case XB_Y:
            std::printf("[Y] HighStand\n");
            client.HighStand();
            break;
          case XB_START:
            std::printf("[Start] BalanceStand\n");
            client.BalanceStand();
            break;
          case XB_BACK:
            std::printf("[Back] Sit\n");
            client.Sit();
            break;
          case XB_RB:
            std::printf("[RB] Squat\n");
            client.Squat();
            break;
          case XB_LB: {  // sauvegarde PCD
            if (!sensors) { std::printf("[LB] capteurs désactivés\n"); break; }
            g1s::CloudFrame cloud;
            if (!sensors->GetRecentCloud(pcd_frames, cloud) || cloud.pts.empty()) {
              std::printf("[LB] aucun nuage reçu sur %s\n",
                          args["cloud_topic"].c_str());
              break;
            }
            std::time_t t = std::time(nullptr);
            char ts[32];
            std::strftime(ts, sizeof(ts), "%Y%m%d_%H%M%S", std::localtime(&t));
            std::string path = args["pcd_dir"] + "/cloud_" + ts + ".pcd";
            if (g1s::SavePcd(path, cloud))
              std::printf("[LB] PCD sauvegardé : %s (%zu points, frame_id=%s)\n",
                          path.c_str(), cloud.pts.size(), cloud.frame_id.c_str());
            else
              std::fprintf(stderr, "[LB] échec écriture %s\n", path.c_str());
            break;
          }
          case XB_L3: {  // état capteurs
            if (!sensors) { std::printf("[L3] capteurs désactivés\n"); break; }
            g1s::ImuSample imu;
            std::printf("[L3] lidar: %llu msgs | imu: %llu msgs\n",
                        (unsigned long long)sensors->CloudCount(),
                        (unsigned long long)sensors->ImuCount());
            if (sensors->GetLatestImu(imu))
              std::printf("     imu gyro=(%.3f %.3f %.3f) acc=(%.2f %.2f %.2f)\n",
                          imu.gyro[0], imu.gyro[1], imu.gyro[2],
                          imu.acc[0], imu.acc[1], imu.acc[2]);
            break;
          }
          case XB_GUIDE:
            std::printf("[Xbox] Quitter\n");
            g_exit = 1;
            break;
          default:
            break;
        }
      } else if (ev.type & JS_EVENT_AXIS && ev.number < 8) {
        axes[ev.number] = (float)ev.value / 32767.0f;
      }
    }

    // --- Commande de vitesse depuis les sticks ---
    float vx   = ApplyDeadzone(-axes[AX_LSY]) * kMaxVx;   // stick gauche haut = avancer
    float vy   = ApplyDeadzone(axes[AX_LSX])  * kMaxVy;
    float vyaw = ApplyDeadzone(axes[AX_RSX])  * kMaxVyaw;

    bool targetZero = (vx == 0.f && vy == 0.f && vyaw == 0.f);
    bool changed = (std::fabs(vx - lastVx) > kEps) ||
                   (std::fabs(vy - lastVy) > kEps) ||
                   (std::fabs(vyaw - lastVyaw) > kEps);
    bool resend = moving && !targetZero && (NowMs() - lastCmdMs > kResendMs);

    if (!targetZero && (changed || resend)) {
      client.Move(vx, vy, vyaw);
      lastVx = vx; lastVy = vy; lastVyaw = vyaw;
      lastCmdMs = NowMs();
      moving = true;
      std::printf("Move(%.2f, %.2f, %.2f)\n", vx, vy, vyaw);
    } else if (targetZero && (moving || changed)) {
      client.Move(0.f, 0.f, 0.f);
      client.StopMove();
      lastVx = lastVy = lastVyaw = 0;
      moving = false;
      std::printf("Stops.\n");
    }
  }

  // Sortie propre : stop, sans Damp.
  client.StopMove();
  std::printf("Sortie propre (StopMove uniquement).\n");
  close(js_fd);
  return 0;
}