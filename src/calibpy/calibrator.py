import cv2
import numpy as np
from pathlib import Path

class Calibrator:
    def __init__(self,cols,rows,sq_size):
        self.cols = cols
        self.rows = rows
        self.sq_size = sq_size
        self.objp = np.zeros((rows*cols,3), np.float32)
        self.objp[:,:2] = np.mgrid[0:cols,0:rows].T.reshape(-1,2) * sq_size
        self.subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
        self.reset()
    def reset(self):
        self.objpoints = []
        self.image_names = []
        self.imgpoints = []
        self.img_size = None
        self.rms = None
        self.K = None
        self.dist = None
        self.rvecs = []
        self.tvecs = []
        self.per_image_errors = []
        self.mean_error = None
    def detect_corners(self, image, draw=False):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        found, corners = cv2.findChessboardCorners(gray, (self.cols, self.rows))
        preview = (cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()) if draw else None
        if not found:
            return False, None, preview
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.subpix_criteria)
        if preview is not None:
            cv2.drawChessboardCorners(preview, (self.cols, self.rows), corners, True)
        return True, corners, preview
    def add_img(self, image,name=None):
        if image is None:
            return False
        found, corners, _ = self.detect_corners(image, draw=False)
        if not found:
            return False
        h, w = image.shape[:2]
        if self.img_size is None:
            self.img_size = (w, h)
        elif (w, h) != self.img_size:
            raise ValueError(f"Resolution mismatch on '{name}': {(w, h)} != {self.img_size}")
        self.objpoints.append(self.objp)
        self.imgpoints.append(corners)
        self.image_names.append(name or f"view_{len(self.objpoints):02d}")
        return True

    def add_folder(self, folder_path, extensions=(".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp")):
        folder = Path(folder_path)
        paths = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )
        added = 0
        skipped = []
        for path in paths:
            img = cv2.imread(str(path))
            if img is None:
                skipped.append(path.name)
                continue
            if self.add_img(img, name=path.name):
                added += 1
            else:
                skipped.append(path.name)
        return added, skipped

    def calibrate(self):
        if len(self.objpoints) < 3:
            raise RuntimeError(f"Need at least 3 valid views, currently have {len(self.objpoints)}.")

        if self.img_size is None:
            raise RuntimeError("Image size is unavailable; add valid calibration views first.")
        self.rms, self.K, self.dist, rvecs, tvecs = cv2.calibrateCamera(self.objpoints, self.imgpoints, self.img_size, None, None)
        self.rvecs = list(rvecs)
        self.tvecs = list(tvecs)
        self._compute_reprojection_errors()
        return self.get_results()

    def _compute_reprojection_errors(self):
        self.per_image_errors = []
        all_errors = []
        for name, objp, imgp, rvec, tvec in zip(self.image_names, self.objpoints, self.imgpoints, self.rvecs, self.tvecs):
            projected, _ = cv2.projectPoints(objp, rvec, tvec, self.K, self.dist)
            diff = imgp.reshape(-1, 2) - projected.reshape(-1, 2)
            point_errors = np.linalg.norm(diff, axis=1)
            self.per_image_errors.append((name, float(point_errors.mean())))
            all_errors.append(point_errors)
        self.mean_error = float(np.concatenate(all_errors).mean())

    def get_rotation_matrices(self):
        return [cv2.Rodrigues(r)[0] for r in self.rvecs]
    
    def get_results(self):
        if self.K is None:
            raise RuntimeError("Run calibrate() before calling get_results().")
        return {
            "image_size": self.img_size,
            "num_views": len(self.objpoints),
            "K": self.K,
            "focal_length": (float(self.K[0, 0]), float(self.K[1, 1])),
            "principal_point": (float(self.K[0, 2]), float(self.K[1, 2])),
            "distortion": self.dist.ravel(),
            "rms_error": float(self.rms),
            "mean_error": self.mean_error,
            "per_image_errors": self.per_image_errors,
        }
    def undistort(self, image):
        if self.K is None or self.dist is None:
            raise RuntimeError("Run calibrate() before calling undistort().")
        return cv2.undistort(image, self.K, self.dist)
    def save(self, output_path="calibration_results.npz"):
        if self.K is None:
            raise RuntimeError("Run calibrate() before saving.")
        np.savez(
            Path(output_path),
            K=self.K,
            dist=self.dist,
            rvecs=np.array(self.rvecs),
            rot_matrices=np.array(self.get_rotation_matrices()),
            tvecs=np.array(self.tvecs),
            rms=self.rms,
            mean_error=self.mean_error,
        )