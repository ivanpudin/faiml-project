import sys
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMainWindow, QPushButton, QVBoxLayout, QWidget, QComboBox, QLabel, QTextEdit, QFileDialog, QMessageBox
from PySide6.QtGui import QPixmap
from PySide6.QtCore import Qt


class ProjectUI(QMainWindow):
    def __init__(self, models: dict, classification_function):
        super().__init__()
        self.setWindowTitle("HDD5040 Final Project UI")
        self.setMinimumSize(600,400)
        self.models = models
        self.classification_function = classification_function
        self.selected_image = None


        main = QWidget()
        self.setCentralWidget(main)
        main_layout = QHBoxLayout(main)

        # left pane - Image Preview + Browse
        self.image_label = QLabel("No image selected")
        self.image_label.setMinimumSize(300, 300)
        self.image_label.setStyleSheet(
            "border: 1px solid black;"
        )
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        browse_button = QPushButton("Browse...")
        browse_button.clicked.connect(self.browse_image)

        left_layout = QVBoxLayout()
        left_layout.addWidget(self.image_label, stretch=1)
        left_layout.addWidget(browse_button)


        # middle pane - Model Selection + Run
        self.model_selection_box = QComboBox()
        self.model_selection_box.addItems([model for model in self.models.keys()])

        run_button = QPushButton("Run")
        run_button.clicked.connect(self.run_classification)

        mid_layout = QVBoxLayout()
        mid_layout.addWidget(self.model_selection_box)
        mid_layout.addWidget(run_button)


        # right pane
        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)

        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Output:"))
        right_layout.addWidget(self.output_box)


        # Add the panes to the layout
        main_layout.addLayout(left_layout)
        main_layout.addLayout(mid_layout)
        main_layout.addLayout(right_layout)

    def run_classification(self):
        self.output_box.clear()

        model_name = self.model_selection_box.currentText()
        model = self.models[model_name]
        image = self.selected_image

        if image is None:
            self.output_box.setPlainText("First select an image")
            return

        self.output_box.append(f"Model: {model_name}")
        self.output_box.append(f"Image: {image}")

        result = self.classification_function(model, image)
        self.output_box.append(f"\nResults:\n{result}")

    def browse_image(self):
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Image", "",
                "Images (*.png *.jpg *.jpeg *.bmp *.gif)"
            )
            if not path:
                return

            self.selected_image = path
            pixmap = QPixmap(path)
            if pixmap.isNull():
                QMessageBox.warning(self, "Error", "Could not load that image.")
                return

            # Scale to fit the label while keeping aspect ratio
            self.image_label.setPixmap(
                pixmap.scaled(
                    self.image_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self.image_label.setStyleSheet(
                "border: 1px solid black;"
            )



if __name__== "__main__":
    from models import CustomCNN

    def classify(model, image):
        return "Modify the classify function"

    models = {
        "CustomCNN": CustomCNN()
    }

    app = QApplication([])
    window = ProjectUI(models, classify)
    window.show()
    sys.exit(app.exec())
