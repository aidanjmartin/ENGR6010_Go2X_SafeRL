"""H.264 MP4 writing for the final exam videos (PyAV, libx264, as Go2X_Tello_Team's hw/dog_record.py records the
dog camera). OpenCV's built-in mp4v codec makes files about 20 times larger, too large for GitHub."""
import av


class H264Writer:
    def __init__(self, path, fps, size, crf=23):
        self.c = av.open(str(path), "w")
        self.s = self.c.add_stream("libx264", rate=int(round(fps)))
        self.s.width, self.s.height = size
        self.s.pix_fmt = "yuv420p"
        self.s.options = {"crf": str(crf), "preset": "veryfast"}

    def write(self, bgr):
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        for p in self.s.encode(frame):
            self.c.mux(p)

    def release(self):
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()
