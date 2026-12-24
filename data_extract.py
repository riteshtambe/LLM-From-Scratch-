import os
import random
import pyarrow.parquet as pq
from tqdm import tqdm


def parquet_files_in_dir(directory):
    return sorted([
        filename
        for filename in os.listdir(directory)
        if filename.endswith(".parquet")
        and os.path.isfile(os.path.join(directory, filename))
    ])


def process_files(files, folder_path, output_file):

    vocab = set()

    with open(output_file, "w", encoding="utf-8", newline="\n") as outfile:

        for filename in tqdm(files, desc=os.path.basename(output_file)):

            file_path = os.path.join(folder_path, filename)

            parquet_file = pq.ParquetFile(file_path)

            if "text" not in parquet_file.schema_arrow.names:
                raise ValueError(f"'text' column not found in {filename}")

            for batch in parquet_file.iter_batches(
                batch_size=1000,
                columns=["text"]
            ):

                texts = batch.column(0).to_pylist()

                for text in texts:

                    if isinstance(text, str):

                        text = text + "\n"

                        outfile.write(text)

                        vocab.update(text)

    return vocab


def main():

    # Base directory
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Dataset directory
    folder_path = os.path.join(base_dir, "openwebtext", "plain_text")

    # Output files
    output_file_train = os.path.join(base_dir, "output_train.txt")
    output_file_val = os.path.join(base_dir, "output_val.txt")
    vocab_file = os.path.join(base_dir, "vocab.txt")

    # Configuration
    train_ratio = 0.90

    # 0.125 = 12.5% of dataset (approximately 5.625 GB source data)
    # 1.0   = 100% of dataset
    sample_rate = 0.125

    random.seed(42)

    # Check dataset directory
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Dataset folder not found: {folder_path}")

    # Get all Parquet files
    files = parquet_files_in_dir(folder_path)

    total_files = len(files)

    if total_files < 2:
        raise ValueError("At least 2 Parquet files are required.")

    # Split dataset: 90% training and 10% validation
    split_index = int(total_files * train_ratio)

    files_train = files[:split_index]
    files_val = files[split_index:]

    # Sample training files
    files_train_sampled = random.sample(
        files_train,
        max(1, int(len(files_train) * sample_rate))
    )

    # Sample validation files
    files_val_sampled = random.sample(
        files_val,
        max(1, int(len(files_val) * sample_rate))
    )

    # Display dataset information
    print("\n" + "=" * 60)
    print("DATASET CONFIGURATION")
    print("=" * 60)

    print(f"Dataset path: {folder_path}")
    print(f"Total Parquet files: {total_files}")
    print(f"Training split: {train_ratio * 100:.0f}%")
    print(f"Validation split: {(1 - train_ratio) * 100:.0f}%")
    print(f"Sampling rate: {sample_rate * 100:.2f}%")

    print(f"\nTotal training files: {len(files_train)}")
    print(f"Total validation files: {len(files_val)}")

    print(f"Sampled training files: {len(files_train_sampled)}")
    print(f"Sampled validation files: {len(files_val_sampled)}")

    print("\n" + "=" * 60)
    print("EXTRACTING TRAINING DATA")
    print("=" * 60)

    vocab_train = process_files(
        files_train_sampled,
        folder_path,
        output_file_train
    )

    print("\n" + "=" * 60)
    print("EXTRACTING VALIDATION DATA")
    print("=" * 60)

    vocab_val = process_files(
        files_val_sampled,
        folder_path,
        output_file_val
    )

    # Combine training and validation vocabularies
    vocab = vocab_train.union(vocab_val)

    # Save vocabulary as raw characters to preserve whitespace characters
    with open(vocab_file, "w", encoding="utf-8", newline="") as vfile:
        vfile.write("".join(sorted(vocab)))

    # Calculate actual extracted data sizes
    train_size = os.path.getsize(output_file_train)
    val_size = os.path.getsize(output_file_val)

    total_size = train_size + val_size

    train_gb = train_size / (1024 ** 3)
    val_gb = val_size / (1024 ** 3)
    total_gb = total_size / (1024 ** 3)

    actual_train_ratio = (
        train_size / total_size * 100 if total_size else 0
    )

    actual_val_ratio = (
        val_size / total_size * 100 if total_size else 0
    )

    # Final extraction report
    print("\n" + "=" * 60)
    print("DATA EXTRACTION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Training files processed: {len(files_train_sampled)}")
    print(f"Validation files processed: {len(files_val_sampled)}")

    print(f"\nTraining data size: {train_gb:.3f} GiB")
    print(f"Validation data size: {val_gb:.3f} GiB")
    print(f"Total extracted data: {total_gb:.3f} GiB")

    print(f"\nActual training ratio by bytes: {actual_train_ratio:.2f}%")
    print(f"Actual validation ratio by bytes: {actual_val_ratio:.2f}%")

    print(f"\nTraining vocabulary size: {len(vocab_train)}")
    print(f"Validation vocabulary size: {len(vocab_val)}")
    print(f"Combined vocabulary size: {len(vocab)}")

    print("\nGenerated files:")
    print(f"Training data: {output_file_train}")
    print(f"Validation data: {output_file_val}")
    print(f"Vocabulary file: {vocab_file}")

    print("=" * 60)


if __name__ == "__main__":
    main()