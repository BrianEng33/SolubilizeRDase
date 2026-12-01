import torch
import torch.nn.functional as F
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, ESMProteinTensor, LogitsConfig
from esm.tokenization import get_esm3_model_tokenizers

# 1. Load model and tokenizers (works identically with ESM3InferenceClient via Forge)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ESM3.from_pretrained("esm3-open", device=device)
tokenizers = get_esm3_model_tokenizers()

# 2. Encode the Wild-Type protein ONCE to get the structure & sequence tensors
# (Only place ESMProtein is needed)
wt_protein = ESMProtein.from_pdb("wild_type.pdb")
wt_tensor = model.encode(wt_protein)

# Get special mask token ID for the sequence track
mask_token_id = tokenizers.sequence.mask_token_id

def score_site_saturation(wt_tensor: ESMProteinTensor, seq_idx: int) -> dict[str, float]:
    """
    Scores all 20 amino acids at a 0-based sequence index `seq_idx`
    conditioned on the wild-type structure track.
    """
    # Note: index + 1 accounts for the leading <cls> (BOS) token in ESM3 tensors
    tensor_idx = seq_idx + 1

    # Clone only the sequence tensor; keep structure & coordinates untouched
    masked_seq = wt_tensor.sequence.clone()
    wt_token_id = masked_seq[tensor_idx].item()
    masked_seq[tensor_idx] = mask_token_id

    # Construct a lightweight tensor wrapper with the WT structure track intact
    masked_input = ESMProteinTensor(
        sequence=masked_seq,
        structure=wt_tensor.structure,
        coordinates=wt_tensor.coordinates,
    )

    # Run a single forward pass to get sequence logits
    with torch.no_grad():
        output = model.logits(masked_input, LogitsConfig(sequence=True))

    # Extract log-probabilities at the masked position: shape [vocab_size]
    logits_at_pos = output.logits.sequence[tensor_idx]
    log_probs = F.log_softmax(logits_at_pos, dim=-1)

    wt_log_prob = log_probs[wt_token_id].item()

    # Compute LLR = log P(mut | WT_struct, seq_\i) - log P(WT | WT_struct, seq_\i)
    scores = {}
    for aa in "ACDEFGHIKLMNPQRSTVWY":
        mut_token_id = tokenizers.sequence.convert_tokens_to_ids(aa)
        scores[aa] = log_probs[mut_token_id].item() - wt_log_prob

    return scores

# Example: Score all single mutants at residue index 42 (0-based)
llr_scores = score_site_saturation(wt_tensor, seq_idx=42)
for aa, score in sorted(llr_scores.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"Mutant {aa}: LLR = {score:.3f}")


#• BOS/EOS Offset (seq_idx + 1): model.encode() prepends a <cls> token at index 0 and appends an <eos> token at index L + 1. Always shift 0-based residue indices by + 1 when indexing wt_tensor.sequence or output.logits.sequence.
#• Fixed Structure Conditioning: By passing wt_tensor.structure and wt_tensor.coordinates unchanged, ESM3 predicts amino acid probabilities conditioned on the wild-type 3D backbone geometry.
#• Multi-Mutants: For a variant with multiple mutations (e.g., A42G + L85V), either sum the single-site masked marginal scores for a fast additive approximation, or place the other mutant token IDs into masked_seq before masking each target site to capture epistatic coupling.
