from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
import re
from typing import List, Dict, Tuple, Optional
import sys
import torch
import subprocess
from tqdm import tqdm
import argparse


class IemocapMultimodalEmbedder:
    def __init__(self, model_name: str = "nvidia/omni-embed-nemotron-3b", device: str = None):
        print(f"Loading model: {model_name}", flush=True)
        print("This may take a few minutes for first-time download...", flush=True)
        sys.stdout.flush()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}", flush=True)
        self.model = SentenceTransformer(
            model_name,
            trust_remote_code=True
        )
        self.model[0].processing_kwargs.update({
            "video": {
                "min_pixels": 32 * 14 * 14,
                "max_pixels": 64 * 28 * 28,
                "do_sample_frames": True,
                "fps": 2,
            },
            "audio": {"max_length": 2048000},
        })
        if self.device != "cpu":
            self.model = self.model.to(self.device)
        print("Model loaded successfully!", flush=True)

    def encode_document(self, text: str, video: str = None, audio: str = None, verbose: bool = False) -> np.ndarray:
        doc = {"text": text}
        if video:
            doc["video"] = video
        if audio:
            doc["audio"] = audio
        embedding = self.model.encode_document([doc])[0]
        if hasattr(embedding, 'cpu'):
            embedding = embedding.cpu().numpy()
        if verbose:
            print(f"Vector shape: {embedding.shape}")
            print(f"Vector dtype: {embedding.dtype}")
            print(f"First 10 values: {embedding[:10]}")
            print(f"Mean: {embedding.mean():.4f}, Std: {embedding.std():.4f}")
            print(f"Min: {embedding.min():.4f}, Max: {embedding.max():.4f}")
        return embedding

    def encode_documents_batch(self, documents: List[Dict], batch_size: int = 4) -> np.ndarray:
        embeddings = []
        for i in tqdm(range(0, len(documents), batch_size), desc="Encoding"):
            batch = documents[i:i + batch_size]
            batch_emb = self.model.encode_document(batch)
            if hasattr(batch_emb, 'cpu'):
                batch_emb = batch_emb.cpu().numpy()
            embeddings.append(batch_emb)
        return np.vstack(embeddings)


def parse_transcription_with_timestamps(transcription_path: Path) -> List[Dict]:
    utterances = []
    pattern = re.compile(r"(.+?)_([FM]\d+)\s+\[(.+?)\]\s*:\s*(.+)")
    with open(transcription_path, "r", encoding="latin-1") as f:
        for line in f:
            match = pattern.match(line.strip())
            if match:
                prefix = match.group(1)
                utt_id = match.group(2)
                time_range = match.group(3)
                text = match.group(4).strip()
                start, end = time_range.split("-")
                utterances.append({
                    "utt_id": f"{prefix}_{utt_id}",
                    "episode": prefix,
                    "start": float(start),
                    "end": float(end),
                    "text": text
                })
    return utterances


def load_categorical_labels(cat_path: Path) -> Dict[str, str]:
    labels = {}
    with open(cat_path, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split(":")
            if len(parts) >= 2:
                key = parts[0].strip()
                first_label = parts[1].strip().split(";")[0].strip()
                if first_label:
                    labels[key] = first_label
    return labels


def find_media_path(session_path: Path, episode: str, media_type: str) -> Optional[Path]:
    if media_type == "audio":
        search_path = session_path / "dialog" / "wav"
        pattern = f"{episode}.wav"
    else:
        search_path = session_path / "dialog" / "avi" / "DivX"
        pattern = f"{episode}.avi"

    for ext in ["", ".", "_"]:
        candidate = search_path / f"{pattern}{ext}"
        if ext and candidate.exists():
            return candidate
        if not ext:
            for p in search_path.glob(f"{episode}*"):
                if p.suffix in [".wav", ".avi"]:
                    return p
    return None


def extract_audio_segment(audio_path: Path, start: float, end: float, output_path: Path):
    cmd = [
        "ffmpeg", "-y", "-i", str(audio_path),
        "-ss", str(start), "-to", str(end),
        "-acodec", "libmp3lame", "-q:a", "2",
        str(output_path)
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError:
        pass


def extract_video_segment(video_path: Path, start: float, end: float, output_path: Path):
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-ss", str(start), "-to", str(end),
        "-c:v", "libx264", "-c:a", "aac",
        "-vf", "fps=2,scale=224:224",
        str(output_path)
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError:
        pass


def load_session_multimodal(session_path: Path) -> Tuple[List[Dict], List[str]]:
    transcriptions_dir = session_path / "dialog" / "transcriptions"
    categorical_dir = session_path / "dialog" / "EmoEvaluation" / "Categorical"

    all_labels = {}
    for cat_file in categorical_dir.glob("*_cat.txt"):
        all_labels.update(load_categorical_labels(cat_file))

    documents = []
    labels = []

    for trans_file in transcriptions_dir.glob("*.txt"):
        utterances = parse_transcription_with_timestamps(trans_file)

        for utt in utterances:
            episode = utt["episode"]
            audio_path = find_media_path(session_path, episode, "audio")
            video_path = find_media_path(session_path, episode, "video")

            doc = {"text": utt["text"]}

            if audio_path:
                doc["audio"] = str(audio_path)
                doc["audio_start"] = utt["start"]
                doc["audio_end"] = utt["end"]
            if video_path:
                doc["video"] = str(video_path)
                doc["video_start"] = utt["start"]
                doc["video_end"] = utt["end"]

            documents.append(doc)
            labels.append(all_labels.get(utt["utt_id"], "Unknown"))

    return documents, labels


def extract_and_encode_single(embedder: IemocapMultimodalEmbedder, doc: Dict) -> np.ndarray:
    import tempfile

    temp_files = []
    final_doc = {"text": doc["text"]}

    try:
        if "audio" in doc:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                audio_temp = f.name
                temp_files.append(audio_temp)
            extract_audio_segment(Path(doc["audio"]), doc.get("audio_start", 0), doc.get("audio_end", 60), Path(audio_temp))
            final_doc["audio"] = audio_temp

        if "video" in doc:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                video_temp = f.name
                temp_files.append(video_temp)
            extract_video_segment(Path(doc["video"]), doc.get("video_start", 0), doc.get("video_end", 60), Path(video_temp))
            final_doc["video"] = video_temp

        return embedder.encode_document(**final_doc)
    finally:
        for temp_file in temp_files:
            try:
                Path(temp_file).unlink()
            except:
                pass


def main(iemocap_path: str = None, device: str = None, samples_per_run: int = None):
    print("Starting multimodal embedding...", flush=True)

    embedder = IemocapMultimodalEmbedder(device=device)

    iemocap_path = Path(iemocap_path or Path(__file__).parent / "IEMOCAP_full_release")
    output_dir = Path(__file__).parent / "IEMOCAP_Vector"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 逐个 Session 处理
    for session in ["Session5"]:#, "Session3", "Session4", "Session5"]:
        session_path = iemocap_path / session
        if not session_path.exists():
            print(f"{session} not found, skipping.", flush=True)
            continue

        print(f"\n{'='*60}\nProcessing {session}...\n{'='*60}", flush=True)
        docs, labels = load_session_multimodal(session_path)
        print(f"  Found {len(docs)} utterances", flush=True)

        from collections import Counter
        print("  Label distribution:", flush=True)
        for label, count in Counter(labels).most_common():
            print(f"    {label}: {count}", flush=True)

        output_path = output_dir / f"{session}_embeddings.npz"
        checkpoint_path = output_dir / f"{session}_checkpoint.npz"

        # 断点恢复
        start_idx = 0
        if checkpoint_path.exists():
            try:
                cp = np.load(checkpoint_path, allow_pickle=True)
                start_idx = int(cp["last_idx"]) + 1
                embeddings = list(cp["embeddings"])
                texts = list(cp["texts"])
                valid_labels = list(cp["labels"])
                print(f"\n[RESUMING {session} from sample {start_idx}]", flush=True)
                print(f"[Already processed: {len(embeddings)} samples]", flush=True)
            except Exception as e:
                print(f"Checkpoint loading failed for {session}: {e}, starting from scratch.", flush=True)
                start_idx = 0
                embeddings = []
                texts = []
                valid_labels = []
        else:
            embeddings = []
            texts = []
            valid_labels = []

        # 本次运行已处理的样本计数（仅统计新编码的）
        run_samples_count = 0

        print(f"Encoding documents for {session} (streaming mode)...", flush=True)

        for i, doc in enumerate(tqdm(docs[start_idx:], initial=start_idx, total=len(docs), desc=f"Encoding {session}")):
            actual_idx = i + start_idx
            try:
                emb = extract_and_encode_single(embedder, doc)
                if actual_idx % 100 == 0:
                    print(f"\nSample {actual_idx} vector info:", flush=True)
                    print(f"  Shape: {emb.shape}, dtype: {emb.dtype}", flush=True)
                    print(f"  Mean: {emb.mean():.4f}, Std: {emb.std():.4f}", flush=True)
                    print(f"  Min: {emb.min():.4f}, Max: {emb.max():.4f}", flush=True)

                embeddings.append(emb)
                texts.append(doc["text"])
                valid_labels.append(labels[actual_idx])
                run_samples_count += 1

                # 每50个样本常规保存检查点
                if actual_idx > 0 and actual_idx % 50 == 0:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    try:
                        import torch.xpu
                        if torch.xpu.is_available():
                            torch.xpu.empty_cache()
                    except:
                        pass

                    unique_labels_cp = sorted(list(set(valid_labels)))
                    label_to_idx_cp = {l: idx for idx, l in enumerate(unique_labels_cp)}
                    label_indices_cp = [label_to_idx_cp[l] for l in valid_labels]
                    np.savez_compressed(checkpoint_path,
                                        last_idx=np.array([actual_idx]),
                                        embeddings=np.array(embeddings),
                                        texts=texts,
                                        labels=valid_labels,
                                        label_indices=np.array(label_indices_cp),
                                        label_mapping=label_to_idx_cp)
                    print(f"\n[CHECKPOINT SAVED for {session} at sample {actual_idx}]", flush=True)

                # 分批运行：达到指定样本数后立即保存并退出
                if samples_per_run is not None and run_samples_count >= samples_per_run:
                    print(f"\n[Reached --samples_per_run={samples_per_run}. Saving and exiting...]", flush=True)
                    unique_labels_cp = sorted(list(set(valid_labels)))
                    label_to_idx_cp = {l: idx for idx, l in enumerate(unique_labels_cp)}
                    label_indices_cp = [label_to_idx_cp[l] for l in valid_labels]
                    np.savez_compressed(checkpoint_path,
                                        last_idx=np.array([actual_idx]),
                                        embeddings=np.array(embeddings),
                                        texts=texts,
                                        labels=valid_labels,
                                        label_indices=np.array(label_indices_cp),
                                        label_mapping=label_to_idx_cp)
                    print(f"Checkpoint saved. Script will exit normally.", flush=True)
                    sys.exit(0)

            except Exception as e:
                print(f"\nWarning: Failed to process sample {actual_idx} in {session}: {e}", flush=True)

        # 当前 Session 全部处理完成，保存最终结果
        if not embeddings:
            print(f"No successful embeddings for {session}, skipping save.", flush=True)
            continue

        embeddings_arr = np.vstack(embeddings)
        unique_labels = sorted(list(set(valid_labels)))
        label_to_idx = {l: idx for idx, l in enumerate(unique_labels)}
        label_indices = [label_to_idx[l] for l in valid_labels]

        np.savez_compressed(output_path,
                            embeddings=embeddings_arr,
                            labels=np.array(valid_labels),
                            label_indices=np.array(label_indices),
                            label_mapping=label_to_idx,
                            texts=texts)
        print(f"\nSaved {session} embeddings to {output_path}", flush=True)
        print(f"  Embedding dimension: {embeddings_arr.shape[1]}", flush=True)
        print(f"  Valid samples: {len(embeddings_arr)}", flush=True)

        # 完成后删除检查点
        if checkpoint_path.exists():
            # checkpoint_path.unlink()
            print(f"Removed checkpoint for {session}", flush=True)
            sys.exit(1)


    print("\nAll sessions processed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iemocap_path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, help="e.g., 'xpu', 'cuda', 'cpu'")
    parser.add_argument("--samples_per_run", type=int, default=None,
                        help="每处理这么多样本后自动保存检查点并退出，用于分批运行")
    args = parser.parse_args()
    main(iemocap_path=args.iemocap_path, device=args.device, samples_per_run=args.samples_per_run)