"""v3 ("The Probability Machine"): Tiny Neural Next-Word Predictor in pure NumPy.

Architecture (Bengio et al., 2003 — "A Neural Probabilistic Language Model"):
1. Look up each of the 4 previous words in a learned embedding table E (V x D).
   Words that play similar roles ("holmes"/"lestrade", "opened"/"closed",
   "two"/"three"/"four") drift close together automatically during training.
2. Glue the 4 word vectors end-to-end into one 4*D vector.
3. Pass through one hidden layer with tanh: h = tanh(x @ W1 + b1).
4. Score every word in the vocabulary: logits = h @ W2 + b2, then softmax -> probabilities.

No lookup table, no exact-match crashes, 100% pure NumPy + Adam optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


@dataclass
class NeuralNextWordModel:
    vocab_size: int
    context_window: int
    embed_dim: int
    hidden_dim: int
    E: np.ndarray   # (V, D) word embeddings
    W1: np.ndarray  # (C*D, H) hidden weights
    b1: np.ndarray  # (H,) hidden biases
    W2: np.ndarray  # (H, V) output weights
    b2: np.ndarray  # (V,) output biases

    @classmethod
    def init(
        cls,
        vocab_size: int,
        context_window: int = 4,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        seed: int = 42,
    ) -> "NeuralNextWordModel":
        rng = np.random.default_rng(seed)
        in_dim = context_window * embed_dim
        return cls(
            vocab_size=vocab_size,
            context_window=context_window,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            E=(rng.standard_normal((vocab_size, embed_dim)) * 0.1).astype(np.float32),
            W1=(rng.standard_normal((in_dim, hidden_dim)) * np.sqrt(1.0 / in_dim)).astype(np.float32),
            b1=np.zeros(hidden_dim, dtype=np.float32),
            W2=(rng.standard_normal((hidden_dim, vocab_size)) * np.sqrt(1.0 / hidden_dim)).astype(np.float32),
            b2=np.zeros(vocab_size, dtype=np.float32),
        )

    @property
    def num_parameters(self) -> int:
        return int(self.E.size + self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def forward_logits(self, x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run forward pass; returns `(emb_concat, hidden, logits)`."""
        batch = x_batch.shape[0]
        emb_concat = self.E[x_batch].reshape(batch, self.context_window * self.embed_dim)
        hidden = np.tanh(emb_concat @ self.W1 + self.b1)
        logits = hidden @ self.W2 + self.b2
        return emb_concat, hidden, logits

    def predict_probs(self, context_ids: list[int]) -> np.ndarray:
        """Return a probability distribution over all V words for one 4-word context."""
        if len(context_ids) < self.context_window:
            raise ValueError(f"Need at least {self.context_window} context tokens")
        x = np.array([context_ids[-self.context_window :]], dtype=np.int32)
        _, _, logits = self.forward_logits(x)
        return _softmax(logits)[0]

    def evaluate(self, x_data: np.ndarray, y_data: np.ndarray, batch_size: int = 1024) -> dict:
        """Compute exact held-out perplexity, top-1, and top-5 accuracy (all & non-<unk>)."""
        n = len(x_data)
        loss_sum = 0.0
        top1_hits = 0
        top5_hits = 0

        non_unk_total = 0
        non_unk_loss = 0.0
        non_unk_top1 = 0
        non_unk_top5 = 0

        for start in range(0, n, batch_size):
            xb = x_data[start : start + batch_size]
            yb = y_data[start : start + batch_size]
            _, _, logits = self.forward_logits(xb)
            probs = _softmax(logits)
            target_probs = np.clip(probs[np.arange(len(yb)), yb], 1e-12, 1.0)
            nll = -np.log(target_probs)

            # Deterministic tie-breaking matches argmax on float32 logits.
            pred1 = np.argmax(logits, axis=1)
            top5_idx = np.argpartition(logits, -5, axis=1)[:, -5:]
            hit1 = pred1 == yb
            hit5 = np.any(top5_idx == yb[:, None], axis=1)

            loss_sum += float(nll.sum())
            top1_hits += int(hit1.sum())
            top5_hits += int(hit5.sum())

            nu = yb != 0
            non_unk_total += int(nu.sum())
            non_unk_loss += float(nll[nu].sum())
            non_unk_top1 += int(hit1[nu].sum())
            non_unk_top5 += int(hit5[nu].sum())

        return {
            "num_examples": n,
            "context_miss_count": 0,
            "context_miss_rate": 0.0,
            "perplexity": float(np.exp(loss_sum / n)),
            "top1_accuracy": top1_hits / n,
            "top5_accuracy": top5_hits / n,
            "non_unk_examples": non_unk_total,
            "non_unk_perplexity": float(np.exp(non_unk_loss / non_unk_total)),
            "non_unk_top1_accuracy": non_unk_top1 / non_unk_total,
            "non_unk_top5_accuracy": non_unk_top5 / non_unk_total,
        }

    def generate(
        self,
        prompt_ids: list[int],
        steps: int,
        *,
        greedy: bool = False,
        temperature: float = 0.7,
        allow_unk: bool = False,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Generate `steps` new token IDs one word at a time using a sliding 4-word window."""
        ids = list(prompt_ids)
        for _ in range(steps):
            x = np.array([ids[-self.context_window :]], dtype=np.int32)
            _, _, logits = self.forward_logits(x)
            row = logits[0].astype(np.float64)
            if not allow_unk:
                row[0] = -1e9
            if greedy:
                nxt = int(np.argmax(row))
            else:
                scaled = (row - row.max()) / max(temperature, 1e-6)
                exp = np.exp(scaled)
                probs = exp / exp.sum()
                nxt = int(rng.choice(self.vocab_size, p=probs))
            ids.append(nxt)
        return ids


def train_neural_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    vocab_size: int,
    context_window: int = 4,
    embed_dim: int = 32,
    hidden_dim: int = 128,
    epochs: int = 6,
    batch_size: int = 512,
    learning_rate: float = 0.008,
    min_learning_rate: float = 0.001,
    weight_decay: float = 3e-4,
    seed: int = 42,
) -> tuple[NeuralNextWordModel, list[dict], float]:
    """Train v3 with mini-batch Adam and cosine learning-rate decay.

    Returns `(model, epoch_history, train_seconds)`.
    """
    model = NeuralNextWordModel.init(
        vocab_size=vocab_size,
        context_window=context_window,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        seed=seed,
    )

    params = [model.E, model.W1, model.b1, model.W2, model.b2]
    m_state = [np.zeros_like(p) for p in params]
    v_state = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    rng = np.random.default_rng(seed + 1)
    n_train = len(x_train)
    history: list[dict] = []
    step = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        # Smooth cosine decay from learning_rate down to min_learning_rate
        cosine = 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(epochs, 1)))
        lr = float(min_learning_rate + (learning_rate - min_learning_rate) * cosine)

        perm = rng.permutation(n_train)
        epoch_loss_sum = 0.0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            n = len(xb)

            # 1. Forward pass: embeddings -> tanh hidden layer -> softmax probabilities
            emb_concat, hidden, logits = model.forward_logits(xb)
            probs = _softmax(logits)
            epoch_loss_sum += float(-np.log(np.clip(probs[np.arange(n), yb], 1e-12, 1.0)).sum())

            # 2. Backward pass (backpropagation of cross-entropy loss)
            dlogits = probs
            dlogits[np.arange(n), yb] -= 1.0
            dlogits /= n

            dW2 = hidden.T @ dlogits + weight_decay * model.W2
            db2 = dlogits.sum(axis=0)

            dhidden = dlogits @ model.W2.T
            dz1 = dhidden * (1.0 - hidden * hidden)  # derivative of tanh

            dW1 = emb_concat.T @ dz1 + weight_decay * model.W1
            db1 = dz1.sum(axis=0)

            demb = (dz1 @ model.W1.T).reshape(n, context_window, embed_dim)
            dE = np.zeros_like(model.E)
            np.add.at(dE, xb, demb)
            dE += weight_decay * model.E

            # 3. Adam parameter update
            step += 1
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            grads = [dE, dW1, db1, dW2, db2]
            for param, grad, m, v in zip(params, grads, m_state, v_state):
                m *= beta1
                m += (1.0 - beta1) * grad
                v *= beta2
                v += (1.0 - beta2) * (grad * grad)
                param -= lr * (m / bc1) / (np.sqrt(v / bc2) + eps)

        train_ppl = float(np.exp(epoch_loss_sum / n_train))
        test_metrics = model.evaluate(x_test, y_test)
        history.append(
            {
                "epoch": epoch,
                "lr": round(lr, 6),
                "train_perplexity": round(train_ppl, 3),
                "test_perplexity": round(test_metrics["perplexity"], 3),
                "test_top1_accuracy": round(test_metrics["top1_accuracy"], 5),
                "test_top5_accuracy": round(test_metrics["top5_accuracy"], 5),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            }
        )

    return model, history, time.perf_counter() - t0
