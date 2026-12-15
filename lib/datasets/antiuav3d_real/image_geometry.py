"""Image-space affine transforms and camera projection for real data."""

import cv2
import numpy as np


def _get_third_point(a, b):
    direction = a - b
    return b + np.array([-direction[1], direction[0]], dtype=np.float32)


def get_affine_transform(center, crop_size, output_size):
    """Compute the affine transform from the crop window to the network input and its inverse."""
    width, height = output_size
    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + [0, crop_size[0] * -0.5]
    dst[0] = [width * 0.5, height * 0.5]
    dst[1] = dst[0] + np.array([0, width * -0.5], dtype=np.float32)
    src[2] = _get_third_point(src[0], src[1])
    dst[2] = _get_third_point(dst[0], dst[1])
    return cv2.getAffineTransform(src, dst), cv2.getAffineTransform(dst, src)


def affine_transform(pt, t):
    new_pt = np.array([pt[0], pt[1], 1.], dtype=np.float32).T
    new_pt = np.dot(t, new_pt)
    return new_pt[:2]


def _rot_x(rad):
    c, s = np.cos(float(rad)), np.sin(float(rad))
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, -s],
                     [0.0, s, c]], dtype=np.float64)


def _rot_y(rad):
    c, s = np.cos(float(rad)), np.sin(float(rad))
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad):
    c, s = np.cos(float(rad)), np.sin(float(rad))
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _object_corners(length, width, height):
    """Generate the eight box corners in object coordinates, with axes pointing forward, right, and up."""
    l, w, h = float(length), float(width), float(height)
    return np.array([
        [+l / 2, -w / 2, -h / 2],
        [+l / 2, +w / 2, -h / 2],
        [-l / 2, +w / 2, -h / 2],
        [-l / 2, -w / 2, -h / 2],
        [+l / 2, -w / 2, +h / 2],
        [+l / 2, +w / 2, +h / 2],
        [-l / 2, +w / 2, +h / 2],
        [-l / 2, -w / 2, +h / 2],
    ], dtype=np.float64)


def _offsets_to_camera(obj_pts, roll, pitch, yaw):
    """Rotate the box corners, then express their offsets along the camera axes pointing right, down, and forward."""
    rot = _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)
    rotated = np.asarray(obj_pts, dtype=np.float64) @ rot.T
    return np.stack([rotated[:, 1], -rotated[:, 2], rotated[:, 0]], axis=1)


def project_boxes_to_image(boxes9d, intrinsic_mat, distortion_matrix):

    if distortion_matrix is None:
        distortion_matrix = np.zeros(5, dtype=np.float32)
    else:
        distortion_matrix = np.asarray(distortion_matrix, dtype=np.float64)

    boxes2d = []
    size = []

    for box in boxes9d:
        x, y, z, l, w, h, roll, pitch, yaw = box

        corners_obj = _object_corners(l, w, h)
        corners_camera = _offsets_to_camera(corners_obj, roll, pitch, yaw)
        corners_camera += np.array([x, y, z], dtype=np.float64)

        # The 3D box centers are already in camera coordinates, so project with zero rotation and translation.
        rvec = np.zeros(3, dtype=np.float64)
        tvec = np.zeros(3, dtype=np.float64)
        corners_2d, _ = cv2.projectPoints(corners_camera, rvec, tvec, intrinsic_mat, distortion_matrix)
        corners_2d = corners_2d.reshape(-1, 2)

        x1, y1 = corners_2d.min(axis=0)
        x2, y2 = corners_2d.max(axis=0)
        boxes2d.append([x1, y1, x2, y2])
        size.append(max(abs(x2 - x1), abs(y2 - y1)))

    return np.array(boxes2d), np.array(size)
