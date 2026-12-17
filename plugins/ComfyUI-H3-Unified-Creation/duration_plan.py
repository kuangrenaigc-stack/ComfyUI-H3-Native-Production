"""Pure native-duration contract, vendored at the three job boundaries."""
import math

FPS = 24

MIN_SECONDS = 5
MAX_SECONDS = 15



def native_frames(seconds):
    if type(seconds) is not int or not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise ValueError('Each native segment must request 5..15 whole seconds')
    return 5 + 17 * math.ceil((seconds * FPS - 5) / 17)


def plan_durations(seconds):
    if len(seconds) != 1:
        raise ValueError('Exactly one segment is required')
    frames = native_frames(seconds[0])
    return dict(schema='h3-native-duration-plan/1', segment_seconds=list(seconds),
                segment_frames=[frames], fps=FPS, overlap_frames=0,
                nominal_seconds=seconds[0], output_frames=frames,
                output_seconds=frames / FPS, retimed=False)
