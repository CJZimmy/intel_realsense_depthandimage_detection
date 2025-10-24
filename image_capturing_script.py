import argparse
import pyrealsense2 as rs
import numpy as np
import cv2
import os
import time


def get_next_index(directory, prefix):
    files = [
        f for f in os.listdir(directory) if f.startswith(prefix) and f.endswith(".png")
    ]
    indices = []
    for f in files:
        try:
            idx = int(f.split("_")[1].split(".")[0])
            indices.append(idx)
        except (IndexError, ValueError):
            continue
    return max(indices) + 1 if indices else 0


def run_capture(output_parent_dir: str):
    # Ensure parent output directory exists and create rgb/depth subfolders
    os.makedirs(output_parent_dir, exist_ok=True)
    rgb_dir = os.path.join(output_parent_dir, "rgb")
    depth_dir = os.path.join(output_parent_dir, "depth")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    # Configure the RealSense pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    # Start streaming from the camera
    pipeline.start(config)
    print("Press 's' to save RGB and depth images, 'q' to quit.")

    try:
        count = max(get_next_index(rgb_dir, "rgb"), get_next_index(depth_dir, "depth"))
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            # Create colorized depth for display (JET colormap)
            depth_vis = cv2.convertScaleAbs(depth_image, alpha=0.03)
            depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

            # Display windows
            cv2.imshow("RGB", color_image)
            cv2.imshow("Depth", depth_colormap)

            key = cv2.waitKey(1)
            if key == ord("s"):
                rgb_path = os.path.join(rgb_dir, f"rgb_{count:04d}.png")
                depth_path = os.path.join(depth_dir, f"depth_{count:04d}.png")
                depth_colormap_path = os.path.join(
                    depth_dir, f"depth_colormap_{count:04d}.png"
                )

                cv2.imwrite(rgb_path, color_image)
                cv2.imwrite(depth_path, depth_image)
                # Save JET colorized visualization as an 8-bit PNG
                cv2.imwrite(depth_colormap_path, depth_colormap)
                print(f"Saved {rgb_path}, {depth_path}, and {depth_colormap_path}")
                count += 1
            elif key == ord("q"):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Capture RGB and depth from RealSense and save to a specific folder."
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        help="Parent folder to save captures (creates rgb/ and depth/ subfolders)",
    )
    args = parser.parse_args()

    # Priority: CLI arg > ENV OUTPUT_DIR > default next to script
    if args.output_dir:
        output_parent = args.output_dir
    else:
        env_dir = os.environ.get("OUTPUT_DIR")
        if env_dir:
            output_parent = env_dir
        else:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            output_parent = os.path.join(script_dir, "captures")

    print(f"Saving captures to: {output_parent}")
    run_capture(output_parent)


if __name__ == "__main__":
    main()
