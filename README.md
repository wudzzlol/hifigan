# Neural Vocoder with HiFi-GAN (HW3, DLA)

HiFi-GAN V1 (generator + MPD + MSD) trained on LJSpeech for ~220k steps.
Full TTS: text -> Tacotron2 from SpeechBrain (`speechbrain/tts-tacotron2-ljspeech`, same mel settings as the vocoder) -> mel -> HiFi-GAN -> audio

## Results (UTMOS22, mean $\pm$ std)

| | ground truth | resynthesis | full TTS |
|---|---|---|---|
| LJSpeech (val, 3 utterances) | 4.47 $\pm$ 0.04 | 4.23 $\pm$ 0.08 | 4.23 $\pm$ 0.13 |
| External (5 sentences) | 3.35 $\pm$ 0.27 | 1.75 $\pm$ 0.38 | **3.52 $\pm$ 0.08** |

Full report with training curves and analysis: [REPORT.md](REPORT.md). Training logs: [CometML](https://www.comet.com/143xd/hifigan/jdhwisb1s66xmptvmrhj3kqspu003r92)

## Installation

```bash
pip install -r requirements.txt
```

Python 3.11 recommended. `speechbrain==1.0.3` and `huggingface_hub==0.25.2` are pinned: newer speechbrain upgrades torch, older one breaks with newer huggingface_hub

Download the generator weights and the test dataset:

```bash
python scripts/download_checkpoint.py     # -> generator.pth
python scripts/download_test_data.py      # -> data/test_data (zip from Yandex Disk)
```

Another dataset: `python scripts/download_test_data.py --url <yandex disk link>`

## Demo

`demo_tts.ipynb` runs the full pipeline in Google Colab on any dataset given by a Yandex Disk link (zip with `transcriptions/` and optional `gt_audio/`): synthesis of the dataset and a typed prompt, UTMOS and (if `gt_audio/` is present) resynthesis

## Synthesis

On a custom directory (`<dir>/transcriptions/<utterance_id>.txt`):

```bash
python synthesize.py dataset.data_dir=<dir> synthesizer.output_dir=<save_dir>
```

Text from the command line (inner quotes are needed because of commas):

```bash
python synthesize.py 'synthesizer.text="Hello world, this is a test."' synthesizer.output_dir=<save_dir>
```

Resynthesis (mel from `<dir>/gt_audio/<utterance_id>.wav`, vocoder only):

```bash
python synthesize.py dataset.data_dir=<dir> synthesizer.resynthesize=True synthesizer.output_dir=<save_dir>
```

Generated audio is saved as `<utterance_id>.wav`. Config: `src/configs/synthesize.yaml`

UTMOS for folders of wavs and comparison with ground truth (waveforms, spectrograms, mel L1, LSD, energy above 8 kHz):

```bash
python scripts/calc_mos.py --dirs <save_dir> <dir>/gt_audio
python -m scripts.analyze --pairs tts:<dir>/gt_audio:<save_dir>:unaligned resynth:<dir>/gt_audio:<resynth_dir>:aligned
```

## Training

```bash
python scripts/download_ljspeech.py       # -> data/LJSpeech-1.1
python train.py                           # V1, config src/configs/hifigan.yaml
python train.py model.generator.hidden_dim=128   # V2
python scripts/export_generator.py        # saved/hifigan_v1_final/model_best.pth -> generator.pth
```

Tests: `python -m pytest tests/`
