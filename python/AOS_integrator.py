## Import libraries section ##
import numpy as np
import cv2
import os
import math
from concurrent.futures import ThreadPoolExecutor
from LFR_utils import (
    read_poses_and_images,
    pose_to_virtualcamera,
    init_aos,
    init_window,
)

import pyaos
import glob


####################################################################################################################

#############################Create Poses for Initial Positions###############################################################

# Below are certain functions required to convert the poses to a certain format to be compatabile with the AOS Renderer.


def eul2rotm(theta):
    s_1 = math.sin(theta[0])
    c_1 = math.cos(theta[0])
    s_2 = math.sin(theta[1])
    c_2 = math.cos(theta[1])
    s_3 = math.sin(theta[2])
    c_3 = math.cos(theta[2])
    rotm = np.identity(3)
    rotm[0, 0] = c_1 * c_2
    rotm[0, 1] = c_1 * s_2 * s_3 - s_1 * c_3
    rotm[0, 2] = c_1 * s_2 * c_3 + s_1 * s_3

    rotm[1, 0] = s_1 * c_2
    rotm[1, 1] = s_1 * s_2 * s_3 + c_1 * c_3
    rotm[1, 2] = s_1 * s_2 * c_3 - c_1 * s_3

    rotm[2, 0] = -s_2
    rotm[2, 1] = c_2 * s_3
    rotm[2, 2] = c_2 * c_3

    return rotm


def createviewmateuler(eulerang, camLocation):
    rotationmat = eul2rotm(eulerang)
    translVec = np.reshape((-camLocation @ rotationmat), (3, 1))
    conjoinedmat = np.append(np.transpose(rotationmat), translVec, axis=1)
    return conjoinedmat


def divide_by_alpha(rimg2):
    a = np.stack((rimg2[:, :, 3], rimg2[:, :, 3], rimg2[:, :, 3]), axis=-1)
    return rimg2[:, :, :3] / a


def chunkify_iterator(list, size=100):
    for i in range(0, len(list), size):
        yield list[i : i + size]


"""
Checks if all 13 files are present in each simulation
"""


def filter_valid_simulations(dir_path, batch_size):
    import re
    import os

    numbers = re.compile(r"(\d+)")

    def numericalSort(value):
        parts = numbers.split(value)
        parts[1::2] = map(int, parts[1::2])
        return parts

    thermal_pattern = re.compile(r"(\d+)_(\d+)_pose_([0-9](0?))_thermal\.png")
    ground_truth_pattern = re.compile(r"(\d+)_(\d+)_GT_pose_([0-9](0?))_thermal\.png")
    text_pattern = re.compile(r"(\d+)_(\d+)_Parameters\.txt")

    input_files_glob = glob.glob(f"{dir_path}/*")

    samples_glob = sorted(
        [f for f in input_files_glob if thermal_pattern.search(f)],
        key=numericalSort,
    )

    ground_truth_glob = sorted(
        [f for f in input_files_glob if ground_truth_pattern.search(f)],
        key=numericalSort,
    )
    text_glob = sorted(
        [f for f in input_files_glob if text_pattern.search(f)],
        key=numericalSort,
    )

    valid_simulations = []

    def process_gt(gt):
        # This is required to access the name of the file from the glob path to match the regex
        filename = os.path.basename(gt)
        match = re.match(ground_truth_pattern, filename)
        set_index = match.group(2) if match else None

        if set_index is not None:
            set_index_samples_pattern = re.compile(
                rf"(\d+)_{set_index}_pose_([0-9](0?))_thermal\.png"
            )
            set_index_text_pattern = re.compile(rf"(\d+)_{set_index}_Parameters\.txt")
            samples_for_gt = [
                # NOTE: @rumshaikh: This operation is very inefficient because for 1000 sets, it iterates for 10000 * 1000 times
                f
                for f in samples_glob
                if set_index_samples_pattern.search(f)
            ]
            text_for_gt = [f for f in text_glob if set_index_text_pattern.search(f)]

            if len(text_for_gt) == 1:
                if len(samples_for_gt) == batch_size:
                    valid_simulations.append(
                        {
                            "set_index": set_index,
                            "samples": [
                                cv2.imread(sample) for sample in samples_for_gt
                            ],
                            "samples_base_filename": f"{match.group(1)}_{match.group(2)}",
                            "ground_truth": cv2.imread(gt),
                            "ground_truth_filename": filename,
                            "should_iterate": True,
                        }
                    )
                else:
                    valid_simulations.append(
                        {
                            "set_index": set_index,
                            "samples": [],
                            "should_iterate": False,
                            "reason": "11 images not present",
                        }
                    )
            else:
                valid_simulations.append(
                    {
                        "set_index": set_index,
                        "samples": [],
                        "should_iterate": False,
                        "reason": "Text file not present",
                    }
                )

    with ThreadPoolExecutor(max_workers=5) as executor:
        executor.map(process_gt, ground_truth_glob)

    return valid_simulations


def AOS_integrator(focal_planes):
    import time

    ## path to where the results will be stored
    Download_Location = r"/home/eram/Workspaces/jku/computer_vision_project/results"  ## Enter path to the directory where you want to save the results.
    Integral_Path = os.path.join(
        Download_Location, "integrals"
    )  # Note that your results will be saved to this integrals folder.
    Gt_Path = os.path.join(
        Download_Location, "gt"
    )

    # Check if the directory already exists
    if not os.path.exists(Integral_Path):
        os.makedirs(Integral_Path)
    if not os.path.exists(Gt_Path):
        os.makedirs(Gt_Path)

    #############################Start the AOS Renderer###############################################################
    w, h, fovDegrees = (
        512,
        512,
        50,
    )  # # resolution and field of view. This should not be changed.

    if "window" not in locals() or window is None:  # noqa: F821
        window = pyaos.PyGlfwWindow(w, h, "AOS")

    aos = pyaos.PyAOS(w, h, fovDegrees)

    set_folder = r"/home/eram/Workspaces/jku/computer_vision_project/python"  # Enter path to your LFR/python directory
    aos.loadDEM(os.path.join(set_folder, "zero_plane.obj"))

    ########################## Below we generate the poses for rendering #####################################
    # This is based on how renderer is implemented.
    batch_size = 11  # Or just the number of images
    # Define the directory
    dir_path = "/home/eram/Workspaces/jku/computer_vision_project/input"

    valid_simulations = filter_valid_simulations(dir_path, batch_size)

    # ref_loc is the reference location or the poses of the images. The poses are the same for the dataset and therefore only the images have to be replaced.

    ref_loc = [
        [5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]  # These are the x and y positions of the images. It is of the form [[x_positions],[y_positions]]

    altitude_list = [
        35,
        35,
        35,
        35,
        35,
        35,
        35,
        35,
        35,
        35,
        35,
    ]  # [Z values which is the height]

    site_poses = []
    for i in range(batch_size):
        EastCentered = ref_loc[0][i] - 0.0  # Get MeanEast and Set MeanEast
        NorthCentered = 0.0 - ref_loc[1][i]  # Get MeanNorth and Set MeanNorth
        M = createviewmateuler(
            np.array([0.0, 0.0, 0.0]),
            np.array([ref_loc[0][i], ref_loc[1][i], -altitude_list[i]]),
        )
        ViewMatrix = np.vstack((M, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)))
        camerapose = np.asarray(ViewMatrix.transpose(), dtype=np.float32)
        site_poses.append(
            camerapose
        )  # site_poses is a list now containing all the poses of all the images in a certain format that is accecpted by the renderer.

    ############################# Read the generated images from the simulator and store in a list ###############################################################

    # for simulation_list in valid_simulations:
    #     if simulation_list["should_iterate"]:
    #         for focal_plane in focal_planes:
    #             generate_integral_image(
    #                 aos=aos,
    #                 focal_plane=focal_plane,
    #                 site_poses=site_poses,
    #                 chunk=simulation_list["samples"],
    #                 simulation_list_file_name=simulation_list[
    #                     "samples_base_filename"
    #                 ],
    #                 integral_path=Integral_Path,
    #             )
    #         cv2.imwrite(
    #             os.path.join(
    #                 Integral_Path, simulation_list["ground_truth_filename"]
    #             ),
    #             simulation_list["ground_truth"],
    #         )

    chunks = chunkify_iterator(list=valid_simulations, size=100)

    for chunk in chunks:
        for simulation_list in chunk:
            if simulation_list["should_iterate"]:
                print(
                    f"Generating integral image for set {simulation_list['set_index']}"
                )
                for focal_plane in focal_planes:
                    generate_integral_image(
                        aos=aos,
                        focal_plane=focal_plane,
                        site_poses=site_poses,
                        chunk=simulation_list["samples"],
                        simulation_list_file_name=simulation_list[
                            "samples_base_filename"
                        ],
                        integral_path=Integral_Path,
                    )
                # cv2.imwrite(
                #     os.path.join(
                #         Integral_Path, simulation_list["ground_truth_filename"]
                #     ),
                #     simulation_list["ground_truth"],
                # )
                cv2.imwrite(
                    os.path.join(
                        Gt_Path, simulation_list["ground_truth_filename"]
                    ),
                    simulation_list["ground_truth"],
                )
        time.sleep(0.5)


def generate_integral_image(
    aos, chunk, focal_plane, integral_path, simulation_list_file_name, site_poses
):
    render_fov = 50
    center_index = 5  # this is important, this will be the pose index at which the integration should happen. For example if you have 5 images, lets say you want to integrate all 5 images to the second image position. Then your center_index is 1 as index starts from zero.

    aos.clearViews()  # Every time you call the renderer you should use this line to clear the previous views
    for i in range(len(chunk)):
        aos.addView(
            chunk[i], site_poses[i], "DEM BlobTrack"
        )  # Here we are adding images to the renderer one by one.
    aos.setDEMTransform([0, 0, focal_plane])

    proj_RGBimg = aos.render(
        pose_to_virtualcamera(site_poses[center_index]), render_fov
    )
    tmp_RGB = divide_by_alpha(proj_RGBimg)
    cv2.imwrite(
        os.path.join(
            integral_path,
            f"{simulation_list_file_name}_integral_at_focal_plane_{focal_plane}.png",
        ),
        tmp_RGB,
    )  # Final result. Check the integral result in the integrals folder.


AOS_integrator(focal_planes=[0])
# AOS_integrator(focal_planes=[0, -0.9, -1.8])
