"""Only on the reference CLI's PYTHONPATH. Keep the upstream source untouched."""

import os

if "BWAS_TIMING_DIR" in os.environ:
    import sys
    from pathlib import Path
    from time import perf_counter

    import numpy as np
    import scipy.io
    import scipy.misc
    from PIL import Image

    def read_jpeg(path):
        with Image.open(path) as im:
            return np.array(im)

    def save_pdf(path, array):
        Image.fromarray(array).save(path)

    scipy.misc.imread = read_jpeg
    scipy.misc.imsave = save_pdf
    original_save = scipy.io.savemat

    def save_stats(file, *args, **kwargs):
        res = original_save(file, *args, **kwargs)
        if str(file).endswith("BWAS_result_CDT=3.0.mat"):
            t = perf_counter()
            (Path(os.environ["BWAS_TIMING_DIR"]) / "stat_end.txt").write_text(str(t))
        return res

    scipy.io.savemat = save_stats

    def on_start(frame, event, arg):
        if (
            event == "call"
            and frame.f_code.co_name == "BWAS_run_full_analysis"
            and frame.f_code.co_filename.endswith("BWAS_cpu.py")
        ):
            sys.setprofile(None)
            p = Path(os.environ["BWAS_TIMING_DIR"]) / "begin.txt"
            p.write_text(str(perf_counter()))

    if Path(sys.argv[0]).name == "BWAS_main.py":
        sys.setprofile(on_start)
