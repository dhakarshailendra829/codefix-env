import torch
from torch import nn
class RewardMLP(nn.Module):
    """Small neural network that predicts normalized code-fix rewards."""
    INPUT_DIM = 8
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(self.INPUT_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.float())
    def predict(
        self,
        tests_passed_ratio: float,
        step_ratio: float,
        hints_used: float,
        diff_score: float,
        prev_score: float,
        action_type_id: float,
        code_len_ratio: float,
        test_count: float,
    ) -> float:
        features = torch.tensor(
            [[
                tests_passed_ratio,
                step_ratio,
                hints_used,
                diff_score,
                prev_score,
                action_type_id,
                code_len_ratio,
                test_count,
            ]],
            dtype=torch.float32,
        )
        self.eval()
        with torch.no_grad():
            result = self(features)
        return float(result.item())
