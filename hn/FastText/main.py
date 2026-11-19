
#!/usr/bin/env python3

"""
Compare different similarity measures using Hindi word embeddings
and check how closely they match human similarity scores from
the RG-63 dataset.

The script supports fastText and GloVe word vectors.

Similarity measures used:
- Cosine similarity
- Euclidean distance
- Manhattan distance
- Dot product
- KL divergence
- Jensen-Shannon divergence

Dataset format:
word1    word2    human_score

Vector file format:
word    value1 value2 value3 ...

The default vectors are Hindi fastText embeddings.
"""

import argparse
import csv
import gzip
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


# Paths used by the project
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DATASET_PATH = PROJECT_ROOT / "Dataset" / "Hin-RG63.txt"
OUTPUT_PATH = SCRIPT_DIR / "hin_rg63_fasttext_results.csv"

VECTOR_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.hi.300.vec.gz"
VECTOR_PATH = PROJECT_ROOT / "Dataset" / "cc.hi.300.vec.gz"

NUKTA = "\u093c"


# Text processing

def normalize(word):
    """Clean up Hindi words so their Unicode representation is consistent."""
    return unicodedata.normalize("NFC", word.strip())


def remove_nukta(word):
    """Return another spelling of the word without the Devanagari nukta."""
    word = unicodedata.normalize("NFD", word)
    word = word.replace(NUKTA, "")
    return unicodedata.normalize("NFC", word)


# Read the Hindi RG-63 dataset

def load_dataset(file_path):
    word_pairs = []

    with open(file_path, encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):

            parts = line.split()

            if not parts:
                continue

            if len(parts) != 3:
                print(
                    f"Warning: Line {line_number} does not have three fields. Skipping it.",
                    file=sys.stderr
                )
                continue

            word1, word2, score = parts

            try:
                score = float(score)
            except ValueError:
                # Skip header rows or invalid scores
                continue

            word_pairs.append((
                normalize(word1),
                normalize(word2),
                score
            ))

    return word_pairs


# Download fastText vectors if they are not available

def download_vectors(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading vectors from:\n{url}")
    print(f"Saving file to: {destination}")

    def show_progress(blocks, block_size, total_size):
        downloaded = blocks * block_size

        if total_size > 0:
            percentage = min(100, downloaded * 100 / total_size)

            print(
                f"\rDownloaded {downloaded / 1e6:,.0f} MB "
                f"of {total_size / 1e6:,.0f} MB "
                f"({percentage:.1f}%)",
                end="",
                flush=True
            )

    temp_file = destination.with_suffix(destination.suffix + ".part")

    urllib.request.urlretrieve(
        url,
        temp_file,
        reporthook=show_progress
    )

    temp_file.replace(destination)

    print("\nDownload completed.")


# Open normal or compressed vector files

def open_vector_file(file_path):
    if str(file_path).endswith(".gz"):
        return gzip.open(
            file_path,
            "rt",
            encoding="utf-8",
            errors="ignore"
        )

    return open(
        file_path,
        encoding="utf-8",
        errors="ignore"
    )


# Load only the vectors needed for the dataset

def load_vectors(file_path, required_words):
    required_words = set(required_words)

    # Also check alternative spellings without nukta
    words_to_find = required_words | {
        remove_nukta(word) for word in required_words
    }

    word_vectors = {}
    vector_size = None

    def all_words_found():
        return all(
            word in word_vectors or remove_nukta(word) in word_vectors
            for word in required_words
        )

    with open_vector_file(file_path) as file:

        for line_number, line in enumerate(file, 1):

            if line_number % 250000 == 0:
                print(
                    f"\rScanned {line_number:,} lines. "
                    f"Found {len(word_vectors)} words.",
                    end="",
                    flush=True
                )

            parts = line.rstrip().split(" ")

            if not parts:
                continue

            # Some vector files start with vocabulary size and dimensions
            if vector_size is None:

                if len(parts) == 2 and all(part.isdigit() for part in parts):
                    continue

                vector_size = len(parts) - 1

            if len(parts) < vector_size + 1:
                continue

            word = normalize(" ".join(parts[:-vector_size]))

            if word in words_to_find and word not in word_vectors:

                try:
                    word_vectors[word] = np.asarray(
                        parts[-vector_size:],
                        dtype=np.float64
                    )
                except ValueError:
                    continue

                if all_words_found():
                    break

    print()

    return word_vectors, vector_size


# Find a word in the loaded vectors

def get_vector(word, word_vectors):

    if word in word_vectors:
        return word_vectors[word]

    # Try the spelling without nukta if the original is missing
    return word_vectors.get(remove_nukta(word))


# Similarity and distance calculations

def cosine_similarity(vec1, vec2):

    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def euclidean_distance(vec1, vec2):
    return float(np.sqrt(np.sum((vec1 - vec2) ** 2)))


def manhattan_distance(vec1, vec2):
    return float(np.sum(np.abs(vec1 - vec2)))


def dot_product(vec1, vec2):
    return float(np.dot(vec1, vec2))


# Convert vectors into probability distributions for KL and JS

def softmax(vector, temperature=1.0):

    values = vector / temperature
    values = values - np.max(values)

    exp_values = np.exp(values)

    return exp_values / np.sum(exp_values)


def kl_divergence(p, q, epsilon=1e-12):

    p = np.clip(p, epsilon, None)
    q = np.clip(q, epsilon, None)

    return float(np.sum(p * np.log(p / q)))


def js_divergence(p, q):

    average = 0.5 * (p + q)

    return (
        0.5 * kl_divergence(p, average)
        + 0.5 * kl_divergence(q, average)
    )


# Store all the measures in one place.
# The last value indicates whether a higher score means more similarity.

MEASURES = {
    "cosine": (cosine_similarity, False, True),
    "euclidean": (euclidean_distance, False, False),
    "manhattan": (manhattan_distance, False, False),
    "dot": (dot_product, False, True),
    "kl": (kl_divergence, True, False),
    "js": (js_divergence, True, False),
}


# Main program

def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--vectors", "--glove",
        dest="vectors",
        default=str(VECTOR_PATH),
        help="Path to the word vector file"
    )

    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Hindi fastText vectors if the file is missing"
    )

    parser.add_argument(
        "--dataset",
        default=str(DATASET_PATH),
        help="Path to the Hindi RG-63 dataset"
    )

    parser.add_argument(
        "--out",
        default=str(OUTPUT_PATH),
        help="Where to save the results"
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature value used for KL and JS divergence"
    )

    args = parser.parse_args()

    # Load the dataset
    word_pairs = load_dataset(args.dataset)

    print(f"\nLoaded {len(word_pairs)} word pairs.")

    # Collect all unique words from the dataset
    required_words = {
        word
        for word1, word2, _ in word_pairs
        for word in (word1, word2)
    }

    # Check whether the vector file exists
    if not Path(args.vectors).exists():

        if args.download:
            download_vectors(VECTOR_URL, args.vectors)

        else:
            sys.exit(
                f"Vector file not found: {args.vectors}\n"
                "Run the script with --download to get the fastText vectors."
            )

    # Load the required word embeddings
    print("\nLoading word vectors...")

    word_vectors, vector_size = load_vectors(
        args.vectors,
        required_words
    )

    print(f"Loaded {len(word_vectors)} word vectors.")
    print(f"Vector dimensions: {vector_size}")

    results = []
    missing_words = set()

    # Calculate similarity and distance for each word pair
    for word1, word2, human_score in word_pairs:

        vec1 = get_vector(word1, word_vectors)
        vec2 = get_vector(word2, word_vectors)

        if vec1 is None:
            missing_words.add(word1)

        if vec2 is None:
            missing_words.add(word2)

        # Skip pairs where either word is missing
        if vec1 is None or vec2 is None:
            continue

        # Probability distributions are needed for KL and JS
        prob1 = softmax(vec1, args.temperature)
        prob2 = softmax(vec2, args.temperature)

        row = {
            "word1": word1,
            "word2": word2,
            "human": human_score
        }

        for name, (function, needs_probability, _) in MEASURES.items():

            if needs_probability:
                row[name] = function(prob1, prob2)
            else:
                row[name] = function(vec1, vec2)

        results.append(row)

    # Show how many pairs were successfully processed
    print(f"\nPairs covered: {len(results)} / {len(word_pairs)}")

    if missing_words:
        print(
            f"Words missing from the vocabulary ({len(missing_words)}):"
        )
        print(", ".join(sorted(missing_words)))

    # Save individual pair results to a CSV file
    columns = ["word1", "word2", "human"] + list(MEASURES.keys())

    with open(
        args.out,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for row in results:

            clean_row = {
                key: round(row[key], 6)
                if isinstance(row[key], float)
                else row[key]
                for key in columns
            }

            writer.writerow(clean_row)

    print(f"\nResults saved to: {args.out}")

    # Display the results in the terminal
    print("\nIndividual word pair results:\n")

    print(
        f"{'Word 1':<14}"
        f"{'Word 2':<14}"
        f"{'Human':>8}"
        + "".join(f"{name:>12}" for name in MEASURES)
    )

    for row in results:

        print(
            f"{row['word1']:<14}"
            f"{row['word2']:<14}"
            f"{row['human']:>8.2f}"
            + "".join(
                f"{row[name]:>12.4f}"
                for name in MEASURES
            )
        )

    # Compare the calculated scores with human judgments
    if len(results) < 3:

        print("\nNot enough word pairs to calculate correlations.")
        return

    human_scores = np.array([
        row["human"] for row in results
    ])

    print(
        "\nCorrelation with human judgments "
        "(distance scores are reversed so higher means more similar)"
    )

    print(
        f"{'Measure':<14}"
        f"{'Spearman ρ':>13}"
        f"{'p-value':>12}"
        f"{'Pearson r':>13}"
        f"{'p-value':>12}"
    )

    for name, (_, _, higher_is_similar) in MEASURES.items():

        calculated_scores = np.array([
            row[name] for row in results
        ])

        # Reverse distances so they can be compared in the same direction
        if not higher_is_similar:
            calculated_scores = -calculated_scores

        spearman_value, spearman_p = spearmanr(
            human_scores,
            calculated_scores
        )

        pearson_value, pearson_p = pearsonr(
            human_scores,
            calculated_scores
        )

        print(
            f"{name:<14}"
            f"{spearman_value:>13.4f}"
            f"{spearman_p:>12.2e}"
            f"{pearson_value:>13.4f}"
            f"{pearson_p:>12.2e}"
        )


if __name__ == "__main__":
    main()