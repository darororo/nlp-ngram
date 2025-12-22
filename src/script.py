import re
import random
from collections import defaultdict, Counter
import math
from pathlib import Path
# import matplotlib.pyplot as plt

# ============================================================================
# PART 1: DATA COLLECTION AND PREPROCESSING
# ============================================================================
# ROOT_DIR: Path = Path.cwd().parent

def load_corpus(filepath='corpus.txt'):
    """
    Load text corpus from file
    """
    print(f"Loading corpus from {filepath}...")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        print(f"  ✓ Loaded {len(text)} characters")
        return text
    except FileNotFoundError:
        print(f"  ✗ Error: File '{filepath}' not found")
        return None


def tokenize_text(text, vocab_size=5000):
    """
    Tokenize text using regular expressions and limit vocabulary size
    Applies concepts from Lecture 01-02: Regular Expressions
    Replaces rare tokens with <UNK> (unknown token)
    """
    # Regular expression tokenization: \b\w+\b matches word boundaries
    # [.,!?;] matches punctuation
    tokens = re.findall(r'\b\w+\b|[.,!?;]', text.lower())
    
    # Count token frequencies (TYPE vs TOKEN distinction from Lecture 03)
    token_counts = Counter(tokens)
    
    print(f"\nToken Statistics:")
    print(f"  Total TOKENS: {len(tokens)}")
    print(f"  Unique TYPES: {len(token_counts)}")
    
    # Keep only top vocab_size tokens
    vocab = set([token for token, _ in token_counts.most_common(vocab_size)])
    
    # Replace rare tokens with <UNK> (handling unknown words - Lecture 06)
    processed_tokens = [token if token in vocab else '<UNK>' for token in tokens]
    
    print(f"  Vocabulary size (limited): {len(vocab)}")
    print(f"  <UNK> tokens: {processed_tokens.count('<UNK>')}")
    
    return processed_tokens, vocab


def split_dataset(tokens, train_ratio=0.7, val_ratio=0.1):
    """
    Split tokens into train/validation/test sets
    - Training set: to estimate n-gram probabilities
    - Validation set: to tune hyperparameters (λ and k)
    - Test set: for final evaluation (perplexity)
    """
    total = len(tokens)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    
    train_set = tokens[:train_end]
    val_set = tokens[train_end:val_end]
    test_set = tokens[val_end:]
    
    print(f"\nDataset Split:")
    print(f"  Training:   {len(train_set):6d} tokens ({train_ratio*100:.0f}%)")
    print(f"  Validation: {len(val_set):6d} tokens ({val_ratio*100:.0f}%)")
    print(f"  Testing:    {len(test_set):6d} tokens ({(1-train_ratio-val_ratio)*100:.0f}%)")
    
    return train_set, val_set, test_set


# ============================================================================
# PART 2: N-GRAM LANGUAGE MODELS (Lecture 05)
# ============================================================================

class NgramModel:
    """
    Base class for n-gram language models
    Implements Maximum Likelihood Estimation (MLE) from Lecture 05
    """
    
    def __init__(self, n=4):
        self.n = n
        self.ngrams = defaultdict(Counter)  # Count(w_n-1, w_n)
        self.context_counts = Counter()      # Count(w_n-1)
        self.vocab = set()
        
    def train(self, tokens):
        """
        Build n-gram counts from training data
        Uses MLE: P(w_n | w_n-1) = Count(w_n-1, w_n) / Count(w_n-1)
        """
        print(f"\nTraining {self.n}-gram model...")
        
        # Build vocabulary
        self.vocab = set(tokens)
        
        # Add <s> padding for start of sequence (Lecture 05)
        padded = ['<s>'] * (self.n - 1) + tokens
        
        # Count n-grams using sliding window
        for i in range(len(padded) - self.n + 1):
            context = tuple(padded[i:i + self.n - 1])
            word = padded[i + self.n - 1]
            self.ngrams[context][word] += 1
            self.context_counts[context] += 1
        
        print(f"  Trained on {len(tokens)} tokens")
        print(f"  Unique {self.n-1}-gram contexts: {len(self.ngrams)}")
        print(f"  Vocabulary size: {len(self.vocab)}")
    
    def get_probability(self, context, word):
        """Get probability P(word | context) - to be overridden"""
        raise NotImplementedError


class BackoffModel(NgramModel):
    """
    LM1: Backoff method (unsmoothed) - Lecture 06
    
    Algorithm:
    1. Try full n-gram context
    2. If not found, back off to (n-1)-gram
    3. Continue until unigram
    4. If still not found, return uniform probability
    
    This handles zero-probability n-grams by using shorter contexts
    """
    
    def __init__(self, n=4):
        super().__init__(n)
        self.name = "Backoff (Unsmoothed)"
    
    def get_probability(self, context, word):
        """
        Backoff: P(w_n | w_n-k+1...w_n-1) 
        Try full context first, progressively back off to shorter contexts
        """
        context = tuple(context)
        
        # Try full context first, then progressively shorter contexts
        for i in range(len(context)):
            current_context = context[i:]
            if current_context in self.ngrams and word in self.ngrams[current_context]:
                count = self.ngrams[current_context][word]
                total = self.context_counts[current_context]
                return count / total if total > 0 else 1e-10
        
        # Fallback to uniform probability over vocabulary
        return 1.0 / len(self.vocab) if len(self.vocab) > 0 else 1e-10


class InterpolationModel(NgramModel):
    """
    LM2: Linear Interpolation with Add-k Smoothing - Lecture 06
    
    Interpolation formula:
    P̂(w_n | w_n-2, w_n-1) = λ₁P(w_n) + λ₂P(w_n|w_n-1) + λ₃P(w_n|w_n-2,w_n-1)
    where Σλᵢ = 1
    
    Add-k Smoothing formula:
    P_add-k(w_n | w_n-1) = (Count(w_n-1, w_n) + k) / (Count(w_n-1) + k|V|)
    
    This combines multiple n-gram orders and handles zero-probability n-grams
    """
    
    def __init__(self, n=4, lambda_values=None, k=0.1):
        super().__init__(n)
        self.name = f"Interpolation (λs) + Add-k (k={k})"
        self.k = k
        
        # Lambda values for interpolation (Lecture 06)
        # Higher λ for higher-order n-grams (more specific context)
        if lambda_values is None:
            self.lambdas = [0.1, 0.2, 0.3, 0.4][:n]
        else:
            self.lambdas = lambda_values
            
        # Normalize lambdas to sum to 1
        total = sum(self.lambdas)
        self.lambdas = [l / total for l in self.lambdas]
        
        # Build lower-order models during training
        self.lower_order_models = []
    
    def train(self, tokens):
        """Train all n-gram orders (1-gram through n-gram)"""
        super().train(tokens)
        
        # Train lower-order models for interpolation
        for order in range(1, self.n):
            model = NgramModel(order)
            model.train(tokens)
            self.lower_order_models.append(model)
        
        print(f"  Lambda values: {[f'{l:.3f}' for l in self.lambdas]}")
        print(f"  Add-k smoothing parameter k: {self.k}")
    
    def get_probability(self, context, word):
        """
        Interpolated probability with add-k smoothing:
        
        P̂(wₙ|context) = Σᵢ λᵢ × P_add-k(wₙ|contextᵢ)
        
        where P_add-k(wₙ|c) = (Count(c,wₙ) + k) / (Count(c) + k×|V|)
        """
        context = tuple(context)
        prob = 0.0
        vocab_size = len(self.vocab)
        
        # Highest order n-gram with add-k smoothing
        if context in self.ngrams:
            count = self.ngrams[context].get(word, 0)
            total = self.context_counts[context]
            prob += self.lambdas[-1] * (count + self.k) / (total + self.k * vocab_size)
        else:
            # Context never seen, use smoothed uniform probability
            prob += self.lambdas[-1] * self.k / (self.k * vocab_size)
        
        # Lower-order n-grams with add-k smoothing
        for i, model in enumerate(self.lower_order_models[::-1]):
            if len(context) >= model.n - 1:
                lower_context = context[-(model.n-1):] if model.n > 1 else ()
                if lower_context in model.ngrams:
                    count = model.ngrams[lower_context].get(word, 0)
                    total = model.context_counts[lower_context]
                    prob += self.lambdas[-(i+2)] * (count + self.k) / (total + self.k * vocab_size)
                else:
                    prob += self.lambdas[-(i+2)] * self.k / (self.k * vocab_size)
        
        return max(prob, 1e-10)


# ============================================================================
# PART 3: EVALUATION (Lecture 05)
# ============================================================================

def calculate_perplexity(model, test_tokens):
    """
    Calculate perplexity - Lecture 05
    
    Perplexity formula:
    PP(W) = P(w₁w₂...wₙ)^(-1/N)
    
    Using chain rule:
    PP(W) = ∏ᵢ P(wᵢ|w₁...wᵢ₋₁)^(-1/N)
    
    In log space (to avoid underflow):
    log PP(W) = -1/N × Σᵢ log P(wᵢ|w₁...wᵢ₋₁)
    PP(W) = exp(log PP(W))
    
    Lower perplexity = better model
    Better at predicting the test data
    """
    print(f"\nEvaluating {model.name}...")
    
    padded = ['<s>'] * (model.n - 1) + test_tokens
    log_prob_sum = 0.0
    N = 0
    
    for i in range(len(padded) - model.n + 1):
        context = tuple(padded[i:i + model.n - 1])
        word = padded[i + model.n - 1]
        
        prob = model.get_probability(context, word)
        log_prob_sum += math.log(prob)
        N += 1
    
    # Perplexity = exp(-1/N × Σ log P(wᵢ))
    perplexity = math.exp(-log_prob_sum / N)
    
    print(f"  Perplexity: {perplexity:.2f}")
    return perplexity


def tune_hyperparameters(train_tokens, val_tokens, n=4):
    """
    Tune hyperparameters λ and k on validation set
    This demonstrates the practical use of validation data
    """
    print("\n" + "="*70)
    print("HYPERPARAMETER TUNING ON VALIDATION SET")
    print("="*70)
    
    best_perplexity = float('inf')
    best_params = {}
    results = []
    
    # Try different k values
    k_values = [0.01, 0.1, 0.5, 1.0]
    
    for k in k_values:
        # Use default lambda values
        model = InterpolationModel(n=n, k=k)
        model.train(train_tokens)
        perplexity = calculate_perplexity(model, val_tokens)
        results.append((k, perplexity))
        
        if perplexity < best_perplexity:
            best_perplexity = perplexity
            best_params = {'k': k}
    
    print(f"\nBest hyperparameters: k={best_params['k']}")
    print(f"Best validation perplexity: {best_perplexity:.2f}")
    
    return best_params, results


# ============================================================================
# PART 4: TEXT GENERATION
# ============================================================================

def generate_text(model, num_words=50, seed_text=None):
    """
    Generate text using n-gram model
    Uses probability distribution to sample next word
    """
    if seed_text:
        context = seed_text.lower().split()[-(model.n-1):]
    else:
        context = ['<s>'] * (model.n - 1)
    
    generated = list(context) if seed_text else []
    
    for _ in range(num_words):
        context_tuple: tuple[Unknown, ...] = tuple(context[-(model.n-1):])
        
        # Get probability distribution for next word
        if context_tuple in model.ngrams:
            candidates = model.ngrams[context_tuple]
            words = list(candidates.keys())
            probs = [model.get_probability(context_tuple, w) for w in words]
            
            # Normalize probabilities
            total = sum(probs)
            if total > 0:
                probs = [p / total for p in probs]
                next_word = random.choices(words, weights=probs)[0]
            else:
                next_word = random.choice(words)
        else:
            # If context not found, sample from vocabulary
            next_word = random.choice(list(model.vocab)) if model.vocab else '<UNK>'
        
        generated.append(next_word)
        context.append(next_word)
    
    # Clean up output
    text = ' '.join(generated)
    text = text.replace(' .', '.').replace(' ,', ',').replace(' ;', ';')
    text = text.replace(' <s>', '').replace('<s>', '')
    
    return text.strip()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("="*70)
    print("N-GRAM LANGUAGE MODEL TEXT GENERATION PROJECT")
    print("Course: I5GIC - Natural Language Processing")
    print("="*70)
    
    # STEP 1: LOAD CORPUS
    print("\n[STEP 1] DATA COLLECTION")
    print("-" * 70)
    raw_text = load_corpus('corpus.txt')
    if raw_text is None:
        print("\nError: Could not load corpus. Exiting.")
        return
    
    # STEP 2: TOKENIZATION (Lecture 01-02: Regular Expressions)
    print("\n[STEP 2] TEXT PREPROCESSING")
    print("-" * 70)
    print("Applying regular expression tokenization...")
    tokens, vocab = tokenize_text(raw_text, vocab_size=5000)
    
    # STEP 3: SPLIT DATASET
    print("\n[STEP 3] DATASET SPLITTING")
    print("-" * 70)
    train_tokens, val_tokens, test_tokens = split_dataset(tokens)
    
    # STEP 4: BUILD LANGUAGE MODELS (Lecture 05 & 06)
    print("\n[STEP 4] BUILDING LANGUAGE MODELS")
    print("="*70)
    
    # LM1: Backoff (Unsmoothed)
    print("\n--- Building LM1: Backoff Model ---")
    lm1 = BackoffModel(n=4)
    lm1.train(train_tokens)
    
    # LM2: Tune hyperparameters on validation set
    print("\n--- Building LM2: Interpolation Model ---")
    best_params, tuning_results = tune_hyperparameters(train_tokens, val_tokens, n=4)
    
    # Train final LM2 with best hyperparameters
    lm2 = InterpolationModel(n=4, k=best_params['k'])
    lm2.train(train_tokens)
    
    # STEP 5: EVALUATION (Lecture 05: Perplexity)
    print("\n[STEP 5] MODEL EVALUATION ON TEST SET")
    print("="*70)
    perplexity1 = calculate_perplexity(lm1, test_tokens)
    perplexity2 = calculate_perplexity(lm2, test_tokens)
    
    print("\n" + "="*70)
    print("FINAL EVALUATION RESULTS")
    print("="*70)
    print(f"LM1 (Backoff):                Perplexity = {perplexity1:.2f}")
    print(f"LM2 (Interpolation + Add-k):  Perplexity = {perplexity2:.2f}")
    
    improvement = ((perplexity1 - perplexity2) / perplexity1) * 100
    print(f"\nBest Model: {'LM2' if perplexity2 < perplexity1 else 'LM1'}")
    if perplexity2 < perplexity1:
        print(f"Improvement: {improvement:.1f}% reduction in perplexity")
    else:
        print(f"Note: LM1 performs {-improvement:.1f}% better")
    
    print("\nInterpretation:")
    print("Lower perplexity indicates better prediction of test data.")
    print("The model is less 'surprised' by the test set.")
    
    # STEP 6: TEXT GENERATION
    print("\n[STEP 6] TEXT GENERATION")
    print("="*70)
    
    seed_texts = [
        "the british",
        "the boers", 
        "battle of",
        "the regiment",
        "book"
    ]
    
    print("\n--- LM1: Backoff Model Generated Text ---")
    for seed in seed_texts:
        print(f"\nSeed: '{seed}'")
        text = generate_text(lm1, num_words=35, seed_text=seed)
        print(f"Generated: {text}")
    
    print("\n\n--- LM2: Interpolation Model Generated Text ---")
    for seed in seed_texts:
        print(f"\nSeed: '{seed}'")
        text = generate_text(lm2, num_words=35, seed_text=seed)
        print(f"Generated: {text}")
    
    # ADDITIONAL ANALYSIS
    print("\n" + "="*70)
    print("STATISTICAL ANALYSIS")
    print("="*70)
    print(f"Corpus Statistics:")
    print(f"  Total tokens:               {len(tokens):,}")
    print(f"  Vocabulary size:            {len(vocab):,}")
    print(f"  <UNK> ratio:                {tokens.count('<UNK>')/len(tokens)*100:.2f}%")
    print(f"\nModel Statistics:")
    print(f"  LM1 unique 3-gram contexts: {len(lm1.ngrams):,}")
    print(f"  LM2 unique 3-gram contexts: {len(lm2.ngrams):,}")
    print(f"\nHyperparameter Tuning Results:")
    for k, perplexity in tuning_results:
        print(f"  k={k:5.2f} → Validation Perplexity = {perplexity:.2f}")
    
    print("\n" + "="*70)
    print("PROJECT COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()