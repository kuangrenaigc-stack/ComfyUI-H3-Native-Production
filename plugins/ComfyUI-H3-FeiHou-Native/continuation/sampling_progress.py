"""Translate completed worker sampling evaluations into ComfyUI progress."""

import json


class SamplingProgress:
    def __init__(self, job):
        config = json.loads((job / 'config.json').read_text())
        draft = config['h3_draft_steps']
        final = config['infer_steps'] - config['h3_resample_start']
        labels = [('draft', draft), ('final-suffix', final)]
        self.phases = {}
        offset = 0
        for label, steps in labels:
            self.phases[label] = (offset, steps)
            offset += steps
        self.total = offset + 1  # The last tick is worker completion and delivery.
        self.current = 0
        self.active_label = None
        self.completed = 0

    def read(self, stream):
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line.endswith('\n'):
                stream.seek(position)
                return self.current
            self.consume(line)

    def consume(self, line):
        marker, _, event = line.partition(' ')
        if marker in ('H3_PASS_START', 'H3_PASS_COMPLETE'):
            try:
                data = json.loads(event)
            except json.JSONDecodeError:
                return
            label = data.get('label')
            if label not in self.phases:
                self.active_label = None
                return
            offset, steps = self.phases[label]
            if marker == 'H3_PASS_START':
                self.active_label = label
                self.completed = 0
                self.current = max(self.current, offset)
            else:
                self.active_label = None
                if data.get('returncode') == 0 and data.get('output_exists'):
                    self.current = max(self.current, offset + steps)
        elif self.active_label and 'Rank 0 - Level1_Log Run Dit every step cost' in line:
            offset, steps = self.phases[self.active_label]
            self.completed = min(self.completed + 1, steps)
            self.current = max(self.current, offset + self.completed)
