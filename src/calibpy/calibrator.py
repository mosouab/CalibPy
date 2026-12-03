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
        self.objpoints = []
        self.image_names = []
        self.imgpoints = []
        self.subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
    def reset(self):
        self.objpoints = []
        self.imgpoints = []
        self.img_size = None
    def detect_corners(self, image, draw=False):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (self.cols, self.rows))
        preview = image.copy() if draw else None
        if not found:
            return False, None, preview
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.subpix_criteria)
        if preview is not None:
            cv2.drawChessboardCorners(preview, (self.cols, self.rows), corners, True)
        return True, corners, preview
    def add_img(self, image,name=None):
        if image is None:
            return False
        h, w = image.shape[:2]
        if self.img_size is None:
            self.img_size = (w, h)
        elif (w, h) != self.img_size:
            raise ValueError(f"Resolution mismatch on '{name}': {(w, h)} != {self.img_size}")
        found, corners, _ = self.detect_corners(image, draw=False)
        if not found:
            return False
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
            raise RuntimeError(
                f"Need at least 3 valid views, currently have {len(self.objpoints)}."
            )

        if self.img_size is None:
            raise RuntimeError("Image size is unavailable; add valid calibration views first.")
        self.rms, self.K, self.dist, rvecs, tvecs = cv2.calibrateCamera(self.objpoints, self.imgpoints, self.img_size, None, None)
        self.rvecs = list(rvecs)
        self.tvecs = list(tvecs)
        self._compute_reprojection_errors()
        return self.get_results()