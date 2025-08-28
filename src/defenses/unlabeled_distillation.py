class UnlabeledDistiller:
    def __init__(self, teacher, student):
        self.teacher, self.student = teacher, student

    def step(self, x):
        raise NotImplementedError

    def run(self, dataloader, epochs=1):
        raise NotImplementedError
