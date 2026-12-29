"""Request synchronized evaluation and adapter checkpoints on explicit steps."""
from transformers import TrainerCallback


class CheckpointSteps(TrainerCallback):
    def __init__(self, steps):
        self.steps = set(steps)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            control.should_evaluate = True
            control.should_save = True
        return control
