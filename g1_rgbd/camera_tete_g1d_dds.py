"""Acquisition de la caméra de tête du G1-D via DDS (service videohub du robot).

Alternative au flux ZeroMQ (camera_tete_g1d.py) quand le service ZMQ du robot
n'est pas joignable : ici, on interroge directement le service `videohub` du robot
sur le bus DDS (domaine 0), comme le fait VideoClient du SDK (API 1001
GetImageSample). On reçoit des JPEG couleur de la caméra frontale.

ATTENTION : cette source fournit la COULEUR seule (JPEG 1920x1080 constaté).
La profondeur n'est pas disponible par cette voie.

Dépendances : pip install -r requirements.txt  (+ cyclonedds)

Usage :
    python3 g1_rgbd/camera_tete_g1d_dds.py                          # cadence + infos frames
    python3 g1_rgbd/camera_tete_g1d_dds.py --interface enx9cbf0d0140ef
    python3 g1_rgbd/camera_tete_g1d_dds.py --save data/frame.jpg --max-frames 10
"""

import argparse
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

# --- Types IDL unitree_api (reproduits depuis include/unitree/robot/internal/internal_idl_decl) ---
from cyclonedds.idl import IdlStruct
from cyclonedds.idl.types import int32, int64, sequence, uint8


@dataclass
class RequestIdentity_(IdlStruct, typename="unitree_api::msg::dds_::RequestIdentity_"):
    id: int64
    api_id: int64


@dataclass
class RequestLease_(IdlStruct, typename="unitree_api::msg::dds_::RequestLease_"):
    id: int64


@dataclass
class RequestPolicy_(IdlStruct, typename="unitree_api::msg::dds_::RequestPolicy_"):
    priority: int32
    noreply: bool


@dataclass
class RequestHeader_(IdlStruct, typename="unitree_api::msg::dds_::RequestHeader_"):
    identity: RequestIdentity_
    lease: RequestLease_
    policy: RequestPolicy_


@dataclass
class Request_(IdlStruct, typename="unitree_api::msg::dds_::Request_"):
    header: RequestHeader_
    parameter: str
    binary: sequence[uint8]


@dataclass
class ResponseStatus_(IdlStruct, typename="unitree_api::msg::dds_::ResponseStatus_"):
    code: int32


@dataclass
class ResponseHeader_(IdlStruct, typename="unitree_api::msg::dds_::ResponseHeader_"):
    identity: RequestIdentity_
    status: ResponseStatus_


@dataclass
class Response_(IdlStruct, typename="unitree_api::msg::dds_::Response_"):
    header: ResponseHeader_
    data: str
    binary: sequence[uint8]


API_ID_GET_IMAGE_SAMPLE = 1001  # videohub / GetImageSample (voir video_api.hpp du SDK)
TOPIC_REQUEST = "rt/api/videohub/request"
TOPIC_RESPONSE = "rt/api/videohub/response"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--interface", default="enx9cbf0d0140ef", help="interface réseau vers le robot")
    p.add_argument("--domain", type=int, default=0, help="domaine DDS")
    p.add_argument("--save", default="", help="chemin pour sauvegarder la dernière frame (ex: data/frame.jpg)")
    p.add_argument("--max-frames", type=int, default=0, help="arrête après N frames (0 = infini)")
    a = p.parse_args()

    os.environ["CYCLONEDDS_URI"] = (
        f'<CycloneDDS><Domain id="{a.domain}"><General><Interfaces>'
        f'<NetworkInterface name="{a.interface}"/></Interfaces></General></Domain></CycloneDDS>'
    )

    from cyclonedds.domain import DomainParticipant
    from cyclonedds.pub import Publisher, DataWriter
    from cyclonedds.sub import Subscriber, DataReader
    from cyclonedds.topic import Topic

    dp = DomainParticipant(a.domain)
    pub = Publisher(dp)
    sub = Subscriber(dp)
    writer = DataWriter(pub, Topic(dp, TOPIC_REQUEST, Request_))
    reader = DataReader(sub, Topic(dp, TOPIC_RESPONSE, Response_))

    n, t0 = 0, time.monotonic()
    req_id = 0
    try:
        while True:
            req_id += 1
            writer.write(
                Request_(
                    header=RequestHeader_(
                        identity=RequestIdentity_(id=req_id, api_id=API_ID_GET_IMAGE_SAMPLE),
                        lease=RequestLease_(id=0),
                        policy=RequestPolicy_(priority=0, noreply=False),
                    ),
                    parameter="",
                    binary=[],
                )
            )
            # attend la réponse correspondante
            deadline = time.monotonic() + 2.0
            frame = None
            while time.monotonic() < deadline:
                for r in reader.take(100):
                    if r.header.identity.id == req_id and r.header.identity.api_id == API_ID_GET_IMAGE_SAMPLE:
                        frame = r
                if frame is not None:
                    break
                time.sleep(0.02)
            if frame is None:
                print("pas de réponse videohub (robot allumé, interface correcte ?)", flush=True)
                continue
            if frame.header.status.code != 0:
                print(f"videohub a répondu code={frame.header.status.code}", flush=True)
                continue
            raw = bytes(frame.binary) if len(frame.binary) > 0 else frame.data.encode()
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"frame {req_id}: {len(raw)} octets non décodables comme JPEG", flush=True)
                continue
            h, w = img.shape[:2]
            if a.save:
                cv2.imwrite(a.save, img)
            n += 1
            dt = time.monotonic() - t0
            if dt >= 2.0:
                print(f"{n / dt:.1f} frames/s, {w}x{h}, {len(raw)} octets JPEG", flush=True)
                n, t0 = 0, time.monotonic()
            if a.max_frames and n >= a.max_frames:
                break
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
