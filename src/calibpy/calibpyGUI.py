import sys
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

try:
    from .calibrator import Calibrator
except ImportError:
    # Allow running this module directly from its package directory.
    from calibrator import Calibrator


class CalibrationWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera Calibration")
        self.resize(960, 720)

        self.calibrator = Calibrator(cols=8, rows=6, sq_size=30.0)
        self.cap = None
        self.current_frame = None
        self.sample_image = None
        self.is_calibrated = False

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Top control bar
        controls = QHBoxLayout()

        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(2, 30)
        self.cols_spin.setValue(8)

        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(2, 30)
        self.rows_spin.setValue(6)

        self.square_spin = QDoubleSpinBox()
        self.square_spin.setRange(1.0, 500.0)
        self.square_spin.setValue(30.0)
        self.square_spin.setSuffix(" mm")

        for spin in (self.cols_spin, self.rows_spin, self.square_spin):
            spin.valueChanged.connect(self.reset_session)

        self.folder_btn = QPushButton("Load Folder")
        self.camera_btn = QPushButton("Start Camera")
        self.snap_btn = QPushButton("Snapshot")
        self.calib_btn = QPushButton("Calibrate")
        self.reset_btn = QPushButton("Reset")

        self.snap_btn.setEnabled(False)

        self.folder_btn.clicked.connect(self.load_folder)
        self.camera_btn.clicked.connect(self.toggle_camera)
        self.snap_btn.clicked.connect(self.take_snapshot)
        self.calib_btn.clicked.connect(self.run_calibration)
        self.reset_btn.clicked.connect(self.reset_session)

        controls.addWidget(QLabel("Cols:"))
        controls.addWidget(self.cols_spin)
        controls.addWidget(QLabel("Rows:"))
        controls.addWidget(self.rows_spin)
        controls.addWidget(QLabel("Square:"))
        controls.addWidget(self.square_spin)
        controls.addStretch()
        controls.addWidget(self.folder_btn)
        controls.addWidget(self.camera_btn)
        controls.addWidget(self.snap_btn)
        controls.addWidget(self.calib_btn)
        controls.addWidget(self.reset_btn)

        # Image preview area
        self.image_label = QLabel("Load an image folder or start the camera.")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(420)
        self.image_label.setStyleSheet("background-color: #1e1e1e; color: #aaaaaa;")

        # Results console
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(200)
        self.log_box.setStyleSheet("font-family: monospace;")

        layout.addLayout(controls)
        layout.addWidget(self.image_label, stretch=1)
        layout.addWidget(self.log_box)

    def _display_image(self, bgr_image):
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)

    def _log(self, text):
        self.log_box.appendPlainText(text)

    def reset_session(self):
        self.is_calibrated = False
        self.sample_image = None
        self.calibrator = Calibrator(
            cols=self.cols_spin.value(),
            rows=self.rows_spin.value(),
            sq_size=self.square_spin.value(),
        )
        self.log_box.clear()
        if self.cap is None:
            self.image_label.clear()
            self.image_label.setText("Session reset. Load a folder or start the camera.")

    def load_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Calibration Images Folder")
        if not folder:
            return

        if self.cap is not None:
            self.toggle_camera()

        self.reset_session()
        try:
            added, skipped = self.calibrator.add_folder(folder)
        except ValueError as err:
            self.calibrator.reset()
            self._log(f"[ERROR] {err}")
            return

        self._log(f"Loaded {added} valid views from {folder} (skipped {len(skipped)}).")
        if skipped:
            self._log(f"Skipped: {', '.join(skipped)}")

        if added > 0:
            first_path = Path(folder) / self.calibrator.image_names[0]
            self.sample_image = cv2.imread(str(first_path))
            _, _, preview = self.calibrator.detect_corners(self.sample_image, draw=True)
            self._display_image(preview)

    def toggle_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.cap = None
                self._log("[ERROR] Could not open camera 0.")
                return
            self.timer.start(30)
            self.camera_btn.setText("Stop Camera")
            self.snap_btn.setEnabled(True)
            self._log("Camera started. Click 'Snapshot' when the checkerboard is detected.")
        else:
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.camera_btn.setText("Start Camera")
            self.snap_btn.setEnabled(False)
            self._log("Camera stopped.")

    def update_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            return

        self.current_frame = frame
        if self.is_calibrated:
            undistorted = self.calibrator.undistort(frame)
            self._display_image(np.hstack((frame, undistorted)))
        else:
            _, _, preview = self.calibrator.detect_corners(frame, draw=True)
            self._display_image(preview)

    def take_snapshot(self):
        if self.current_frame is None:
            return
        try:
            added = self.calibrator.add_img(self.current_frame)
        except ValueError as err:
            self._log(f"[ERROR] {err}")
            return

        if added:
            self.sample_image = self.current_frame.copy()
            self._log(f"Snapshot saved ({len(self.calibrator.objpoints)} total views).")
        else:
            self._log("Checkerboard not detected in current frame.")

    def run_calibration(self):
        try:
            res = self.calibrator.calibrate()
        except RuntimeError as err:
            self._log(f"[ERROR] {err}")
            return

        self.is_calibrated = True
        self.calibrator.save("calibration_results.npz")

        fx, fy = res["focal_length"]
        cx, cy = res["principal_point"]
        dist = np.round(res["distortion"], 6).tolist()

        self._log("\n=== Calibration Results ===")
        self._log(f"Views used     : {res['num_views']}")
        self._log(f"Image size     : {res['image_size'][0]} x {res['image_size'][1]}")
        self._log(f"Focal length   : [{fx:.4f}, {fy:.4f}] px")
        self._log(f"Principal point: [{cx:.4f}, {cy:.4f}] px")
        self._log(f"Distortion     : {dist}")
        self._log(f"RMS error      : {res['rms_error']:.4f} px")
        self._log(f"Mean error     : {res['mean_error']:.4f} px")
        self._log(f"K =\n{np.round(res['K'], 4)}")
        self._log("Saved to calibration_results.npz\n")

        if self.cap is None and self.sample_image is not None:
            undistorted = self.calibrator.undistort(self.sample_image)
            self._display_image(np.hstack((self.sample_image, undistorted)))

    def closeEvent(self, event):
        if self.cap is not None:
            self.timer.stop()
            self.cap.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = CalibrationWindow()
    window.show()
    sys.exit(app.exec())