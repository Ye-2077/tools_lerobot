"""
Minimal example script for converting a dataset to LeRobot format.

We use the Libero dataset (stored in RLDS) for this example, but it can be easily
modified for any other data you have saved in a custom format.

Usage:
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/data

If you want to push your dataset to the Hugging Face Hub, you can use the following command:
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/data --push_to_hub

Note: to run the script, you need to install tensorflow_datasets:
`uv pip install tensorflow tensorflow_datasets`

You can download the raw Libero datasets from https://huggingface.co/datasets/openvla/modified_libero_rlds
The resulting dataset will get saved to the $HF_LEROBOT_HOME directory.
Running this conversion script will take approximately 30 minutes.
"""

import os
import shutil
import h5py
from pathlib import Path
import cv2
import numpy as np

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import tyro

REPO_NAME = "Ye2003/aloha_multi_obj_single_plate"  # Name of the output dataset, also used for the Hugging Face Hub
RAW_DATASET_NAMES = [
    "pick_carrot_and_put_in_plate",
    "pick_pepper_and_put_in_plate"
]  # For simplicity we will combine multiple Libero datasets into one training dataset


def main(data_dir: str, *, push_to_hub: bool = False):
    # Clean up any existing dataset in the output directory
    output_path = HF_LEROBOT_HOME / REPO_NAME
    if output_path.exists():
        shutil.rmtree(output_path)

    # Create LeRobot dataset, define features to store
    # OpenPi assumes that proprio is stored in `state` and actions in `action`
    # LeRobot assumes that dtype of image data is `image`
    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        robot_type="mobile_aloha",
        fps=30,
        features={
            "image": {
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (14,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    # Loop over raw Libero datasets and write episodes to the LeRobot dataset
    # You can modify this for your own data format
    for raw_dataset_name in RAW_DATASET_NAMES:
        hdf5_data_folder = os.path.join(data_dir, raw_dataset_name)
        task = raw_dataset_name.replace("_", " ")
        print(hdf5_data_folder)
        if not os.path.exists(hdf5_data_folder):
            print(f"Warning: {hdf5_data_folder} does not exist.")
            continue
        h5_files = list(Path(hdf5_data_folder).glob("*.hdf5"))
        print(f"Found {len(h5_files)} hdf5 files.")
        for idx, h5_file in enumerate(h5_files):
            print(f"Processing file {idx + 1}/{len(h5_files)}: {h5_file}")
            with h5py.File(h5_file, "r") as f:
                num_steps = f['observations/qpos'].shape[0]
                for step in range(num_steps-1):
                    dataset.add_frame(
                        {
                            "image": f['observations/images/cam_high'][step],
                            "wrist_image": f['observations/images/cam_right_wrist'][step],
                            # "image": cv2.cvtColor(cv2.imdecode(np.frombuffer(f['observations/images/cam_high'][step], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB),
                            # "wrist_image": cv2.cvtColor(cv2.imdecode(np.frombuffer(f['observations/images/cam_right_wrist'][step], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB),
                            "state": np.concatenate((f['observations/qpos'][step, 7:], f['observations/qvel'][step, 7:])),
                            # "state": np.concatenate((f['qpos'][step, 0], f['gripper'][step, 0:])),
                            "actions": f['action'][step, 7:],
                            # "actions": np.concatenate((f['action'][step+1, 0], f['gripper_desired'][step, 0:])),
                            "task": task,
                            # "task": f.attrs['prompt_text'],
                        }
                    )
                dataset.save_episode()

    # Optionally push to the Hugging Face Hub
    if push_to_hub:
        dataset.push_to_hub(
            tags=["zju_mobile_aloha"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)
