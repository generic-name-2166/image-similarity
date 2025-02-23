import time

import numpy as np
import cv2


def include_bytes(file: str, width: int, height: int) -> cv2.Mat:
    with open(file, "rb") as image:
        data = np.frombuffer(image.read(), np.uint8)
    return cv2.Mat(data.reshape(height, width * 4))


def read_floats(file: str, width: int, height: int) -> cv2.Mat:
    with open(file, "rb") as image:
        data = np.frombuffer(image.read(), np.float32)[:width * height]
    return cv2.Mat(data.reshape(height, width))


def main() -> None:
    source = include_bytes("../core-package/examples/source.data", 2160, 1080)
    # template = include_bytes("../core-package/examples/source.data", 2160, 1080)
    template = include_bytes("../core-package/examples/template.data", 333, 239)

    start = time.process_time_ns()
    result = cv2.matchTemplate(source, template, cv2.TM_CCOEFF_NORMED)
    end = time.process_time_ns()
    milliseconds = (end - start) / 1_000_000
    print(cv2.minMaxLoc(result), milliseconds, "ms")

    gray = read_floats("../core-package/examples/gray.data", width=3, height=1)
    gray_template = gray.copy()
    result = cv2.matchTemplate(gray, gray_template, cv2.TM_CCOEFF)
    print(result)

    small_signal = cv2.Mat(np.array([[1, 1, 1], [1, 200, 100], [1, 100, 100]], np.float32))
    small_template = cv2.Mat(np.array([[200, 100], [100, 100]], np.float32))
    result = cv2.matchTemplate(small_signal, small_template, cv2.TM_CCOEFF)
    print(result)


if __name__ == "__main__":
    main()
