from setuptools import setup

setup(
    name="g1_recon",
    version="0.1.0",
    packages=["g1_recon"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/g1_recon"]),
        ("share/g1_recon", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="G1_SCAN",
    maintainer_email="maintainer@g1scan.local",
    description="Offline synthetic RGB-D scan and reconstruction tools.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "synthetic_scan = g1_recon.synthetic_scan:main",
            "reconstruct = g1_recon.reconstruct:main",
            "verify_scale = g1_recon.verify_scale:main",
            "pipeline_backend = g1_recon.pipeline_backend:main",
            "scan_manager = g1_recon.scan_manager:main",
            "operator_ui = g1_recon.operator_ui:main",
            "zone_runner = g1_recon.zone_runner:main",
            "zone_reconstruct = g1_recon.zone_reconstruct:main",
        ],
    },
)
