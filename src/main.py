import sys

from PySide6.QtWidgets import QApplication

import ui
from models import CustomCNN


def classify(model, image):
    return "Modify the classify function"


if __name__ == "__main__":
    models = {"CustomCNN": CustomCNN()}

    app = QApplication([])
    window = ui.ProjectUI(models, classify)
    window.show()
    sys.exit(app.exec())
