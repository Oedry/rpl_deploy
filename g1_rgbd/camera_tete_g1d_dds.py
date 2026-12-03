"""Acquisition de la caméra frontale du G1-D via DDS, avec le binding officiel unitree_sdk2py.

Alternative au flux ZeroMQ (camera_tete_g1d.py) quand le service ZMQ du robot
(ports 55555/55565) n'est pas joignable : ici on interroge le service `videohub`
du robot sur le bus DDS (domaine 0), exactement comme le fait le VideoClient du
SDK (API 1001 GetImageSample). On reçoit des JPEG couleur de la caméra frontale.

ATTENTION : cette source fournit la COULEUR seule (JPEG 1920x1080 constaté).
La profondeur n'existe pas sur ce chemin ; elle n'est diffusée que par le flux
ZeroMQ (port 55565).

Dépendances : pip install -r requirements.txt  (inclut unitree_sdk2py depuis GitHub)

Usage :
    python3 g1_rgbd/camera_tete_g1d_dds.py                          # cadence + infos frames
    python3 g1_rgbd/camera_tete_g1d_dds.py --interface enx9cbf0d0140ef
    python3 g1_rgbd/camera_tete_g1d_dds.py --save data/frame.jpg --max-frames 10
"""

import argparse
import time

import cv2
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--interface", default="enx9cbf0d0140ef", help="interface réseau vers le robot")
    p.add_argument("--domain", type=int, default=0, help="domaine DDS")
    p.add_argument("--timeout", type=float, default=3.0, help="timeout des requêtes videohub (s)")
    p.add_argument("--save", default="", help="chemin pour sauvegarder la dernière frame (ex: data/frame.jpg)")
    p.add_argument("--max-frames", type=int, default=0, help="arrête après N frames (0 = infini)")
    a = p.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.video.video_client import VideoClient

    ChannelFactoryInitialize(a.domain, a.interface)
    client = VideoClient()
    client.SetTimeout(a.timeout)
    client.Init()

    n, t0 = 0, time.monotonic()
    try:
        while True:
            code, jpeg = client.GetImageSample()
            if code != 0 or not jpeg:
                print(f"GetImageSample -> code={code} (robot allumé, interface correcte ?)", flush=True)
                time.sleep(1.0)
                continue
            img = cv2.imdecode(np.frombuffer(bytes(jpeg), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"{len(jpeg)} octets reçus, non décodables comme JPEG", flush=True)
                continue
            if a.save:
                cv2.imwrite(a.save, img)
            h, w = img.shape[:2]
            n += 1
            dt = time.monotonic() - t0
            if dt >= 2.0:
                print(f"{n / dt:.1f} frames/s, {w}x{h}, {len(jpeg)} octets JPEG", flush=True)
                n, t0 = 0, time.monotonic()
            if a.max_frames and n >= a.max_frames:
                break
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
