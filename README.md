# pytorch-chess-bot

A chess engine I built from scratch in PyTorch. It never sees a human game: one network plays both sides, learns from how those games end, and gets better by playing itself. You can play against any saved checkpoint on a PyQt6 board.

This is my first pass at an AlphaZero-style learner. It has the policy-and-value network and the self-play loop, but no tree search yet. [Hearts-NN](https://github.com/two-twentyseven/Hearts-NN) is where I took the full loop, search included.

## How it learns

```mermaid
flowchart LR
  board["Board"] --> enc["855 numbers: 64 squares × 13 piece types + castling, turn, clocks"]
  enc --> net["Policy + value network"]
  net --> pick["Sample a legal move"]
  pick --> game["Self-play game"]
  game --> reward["Win +1, loss −1, draw penalized"]
  reward --> update["REINFORCE update with value baseline"]
  update --> net
```

**Encoding.** Every square gets a 13-way one-hot (empty, six white pieces, six black pieces), plus 23 extra inputs for side to move, castling rights, the fifty-move clock, en passant and repetition.

**Network.** Two convolution branches (3×3 and 5×5) read local patterns, deeper convolutions with squeeze-and-excitation weight the useful channels, and a self-attention block plus residual MLP layers combine the whole board. A policy head scores every move in a fixed move index, illegal moves are masked out, and a value head predicts who is winning.

**Training.** REINFORCE with a learned value baseline and an entropy bonus that decays over training. Draws are penalized, and positions heading toward repetition, stalemate or insufficient material are penalized earlier, so the bot stops shuffling pieces into a draw. Early moves are sampled with a higher temperature for variety.

## Files

| File | What it does |
| --- | --- |
| `tensor_game_conversion.py` | Board to tensor, and the move index |
| `chess_policy_network.py` | The network and legal-move masking |
| `self_play.py` | Batched self-play games and per-move rewards |
| `selection_policy.py` | Temperature sampling over legal moves |
| `train.py` | Replay buffer and the training loop |
| `user_play.py` | PyQt6 board to play a checkpoint |
| `chess_gym/` | The game environment, from [chess-gym](https://github.com/Ryan-Rudes/chess-gym) by Ryan Rudes (MIT) |

## Run it

```bash
pip install torch chess gymnasium numpy cairosvg pillow PyQt6
python train.py                      # short self-play run, saves policy_net.pt
python user_play.py policy_net.pt    # play against it
```

`python unit_test.py` writes an untrained checkpoint if you want to try the board first.

## What's next

I'm rebuilding it around a Rust core so self-play is fast enough to reach 500,000+ games, and adding tree search the way Hearts-NN does.
