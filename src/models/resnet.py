import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class CubeResNet(nn.Module):
    def __init__(self, hidden_dim=512, num_blocks=4):
        super().__init__()
        # Two cubes one-hot encoded: 54*6 + 54*6 = 648 inputs
        self.input_layer = nn.Linear(54 * 6 * 2, hidden_dim)
        # Move embedding used for the World-Model physics task (0..11)
        self.move_emb = nn.Embedding(12, hidden_dim)

        # Shared deep brain
        self.blocks = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(hidden_dim)

        # Head 1: Policy -> scores for all 12 moves (A -> B, solved -> scrambled, scrambled -> solved)
        self.policy_head = nn.Linear(hidden_dim, 12)
        # Head 2: Distance -> estimated moves between current and target
        self.distance_head = nn.Linear(hidden_dim, 1)
        # Head 3: World Model -> predicts all 54 stickers (each 6 colors) after applying a move
        self.world_head = nn.Linear(hidden_dim, 54 * 6)

    def _encode_pair(self, state_a, state_b):
        # Convert integer colors (0..5) to one-hot vectors and concat: (B, 648)
        a = F.one_hot(state_a.long(), num_classes=6).float().flatten(1)
        b = F.one_hot(state_b.long(), num_classes=6).float().flatten(1)
        return torch.cat([a, b], dim=1)

    def _run_backbone(self, x):
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, current, target):
        """Goal-conditioned solver: given current & target cube, predict next move & distance."""
        x = self.input_layer(self._encode_pair(current, target))
        h = self._run_backbone(x)
        move_logits = self.policy_head(h)                 # (B, 12)
        pred_distance = self.distance_head(h).squeeze(-1) # (B,)
        return move_logits, pred_distance

    def predict_next_state(self, state, move_ids):
        """World model: given a cube and a move, predict the resulting 54 stickers."""
        x = self.input_layer(self._encode_pair(state, state)) + self.move_emb(move_ids.long())
        h = self._run_backbone(x)
        return self.world_head(h).view(-1, 54, 6)         # (B, 54, 6)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


