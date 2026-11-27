# Qwen3.8 Flash Next on one DGX Spark: a Thermite hill climb

![Thermite × Mia AI Lab × TensorFold. A Thermite core runs the hill climb on three DGX Sparks: runners 1 and 2 run experiments with Qwen 3.8 Flash on TensorFold and Mia's single-Spark recipe, runner 3 judges every run. Goal 1: prefill speed. Goal 2: decode speed.](assets/mia-tensorfold-thermite.png)

This repository is a fork of [TensorFold](https://github.com/ashhart/TensorFold) where [Thermite](https://github.com/iammrduncan/thermite) hill-climbs [Mia AI Lab's recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold) for serving Qwen3.8 Flash Next on a single DGX Spark. AI agents propose changes to the engine's source, and a judge the agents can't change builds, measures and keeps or refuses each one. It is a collaboration of Thermite, Mia AI Lab and TensorFold, and what it finds goes back to the recipe and to TensorFold.

## Where it stands (2026-11-27)

The climb ran on TensorFold v1.2.3, with the recipe's patches brought to it, for three weeks. Prefill went from 1,603 to 2,730 tokens a second, with every reply to the judge's prompts the same, token for token:

| Run | Prefill, tok/s | Kept changes | Branch |
| --- | --- | --- | --- |
| `flash-next-v123r-prefill-2`, 2026-11-06 to 11-19 | 1,603 → 2,377 (+48%) | 18 | `thermite/flash-next-v123r-prefill-2/champion` |
| `flash-next-v123-prefill-c19-1`, 2026-11-19 to 11-27 | 2,313 → 2,730 (+16%) | 8 | `thermite/flash-next-v123-prefill-c19-1/champion` |

Prefill is the geometric mean of cold prompts of 8,192, 32,768 and 65,536 tokens (2,690, 2,769 and 2,732 tok/s at the end). The second run started from the first's best and served at a 131,072-token window, where the first served at 262,144, so its start (2,313) is lower than the first's end. At the end, decode read 61.9 tok/s for one reply and 169.4 for five at once, on the climb's own bench.

Meanwhile TensorFold reached v1.3.6 and the recipe followed it ([its pull request 94](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/94)). The climb's changes don't apply there as they are. So the climb starts again on this branch, `recipe-v1.3.6`, and carries its 25 kept changes over one by one, each measured again by the judge.

## This branch: `recipe-v1.3.6`

- TensorFold v1.3.6 (`f56b1420`).
- The recipe's patches `0002` to `0005` as its pull request 94 applies them (commit `8c1de69`), one commit each, unchanged.
- Logprobs on Flash Next's CUDA engine, for the judge's quality check: the first token's row (OpenAI `logprobs`) and every prompt row (vLLM's `prompt_logprobs`), carried over from the v1.2.3 base.
- The climb's 25 kept changes, as patches for the v1.2.3 base, in [`recipe/v1.2.3-climb/`](recipe/v1.2.3-climb/README.md). None is applied here: each is an experiment of the new climb.

It is served the way the recipe on v1.3.6 serves it: its `TF_FLASHNEXT_*` settings, fp8 KV, vision, five requests at once, at a 131,072-token window.

## Trying it on a Spark

Both branches build as the recipe's `scripts/prepare.sh` builds TensorFold, with Zig 0.17.0 and the CUDA 13 toolchain of NVIDIA's PyTorch 26.07 container:

```sh
zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast fatbins native
```

Each serves as the recipe's `start.sh` serves it, at the climb's window:

```sh
zig-out/native/bin/tensorfold-native serve <the checkpoint> --name Qwen3.8-Flash-Next \
  --context 131072 --parallel 5 --max-tokens 32768 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --thinking --kv-cache fp8 --vision --vision-max-images 50 --vision-max-videos 4 --vision-image-tokens 16384
```

with `TENSORFOLD_MEMORY_RESERVE_GIB=9` and the recipe's `TENSORFOLD_*` limits. The checkpoint is NVIDIA's `nvidia/Qwen3.8-Flash-Next-FP4-Local` at revision `b9ce18a6`.

- **This branch:** the recipe's v1.3.6 settings, from its `scripts/config.sh` in pull request 94.
- **The climb's best on v1.2.3** (`thermite/flash-next-v123-prefill-c19-1/champion`): the recipe's settings of the v1.1.4 series, which the climb measured with:

  ```sh
  export TF_FLASHNEXT_DRAFTS=6 TF_FLASHNEXT_SAMPLED_HEADS=1 TF_FLASHNEXT_SAMPLE_CAND=1 TF_FLASHNEXT_GATHER_EARLY=1
  export TF_FLASHNEXT_HOST_DRAW_THREADS=7 TF_FLASHNEXT_KEEP_LATE=1 TF_FLASHNEXT_GATHER_READ=pread TF_FLASHNEXT_DRAFT_AHEAD=1
  export TF_FLASHNEXT_WARM_AHEAD=1 TF_FLASHNEXT_PREFILL_TAIL=512 TF_FLASHNEXT_PROMPT_HC2=1 TF_FLASHNEXT_PROMPT_SHARED_DIRECT=1
  export TF_FLASHNEXT_PROMPT_EXPERT_TILE_ROWS=256 TF_FLASHNEXT_HEAD_PIECE=1536 TF_FLASHNEXT_PROMPT_GEMM2=1
  export TF_FLASHNEXT_SHARED_SIDE=1 TF_FLASHNEXT_GDN_LANES=1 TF_FLASHNEXT_CONFIDENCE=-0.4 TF_FLASHNEXT_PRODUCT_STREAMS=5
  ```

The recipe's `tools/exact.py` and benchmark check either one against the recipe as released.

## How the climb runs

- **One Thermite rig:** a core, which runs the hill climb, and three runners, each a DGX Spark. Two run the agents' experiments; one is the judge's alone and measures every change.
- **What agents change:** the engine's source (`zig/src/`, `zig/kernels/`). The serve flags and the recipe's settings stay as the recipe sets them.
- **What wins:** prefill first; a tie on it goes to decode, then to five replies at once, then to the same two decodes sampled with a fixed seed. Decode may not fall more than 2% below the best so far.
- **Quality:** every reply to the judge's fixed prompts, greedy, must be the starting point's, token for token, and a reply with drafts off must equal its drafted twin. The next-token distribution is checked at 43,006 positions of a long text: KL divergence, top-1 agreement and perplexity against the starting point. A change that moves any of them is never kept on its own: it waits for a person's decision, with its numbers.
- **Held back:** the judge's prompts and texts are not in this repository, so no change can be tuned to them.

## Branches

| Branch | What it holds |
| --- | --- |
| `recipe-v1.3.6` | This branch: the new climb's starting point |
| `thermite/flash-next-v123-prefill-c19-1/champion` | The climb's best on v1.2.3: 2,730 tok/s of prefill |
| `thermite/flash-next-v123r-prefill-2/champion` | The first run's best on v1.2.3: 2,377 tok/s |
| `recipe-v1.2.3` | The first climb's starting point: TensorFold v1.2.3 with the recipe's patches `0001` to `0003` brought to it |
| `qwen38-flash-climb` | TensorFold v1.1.4 with the recipe's 17 patches, as it was published |
| `stock-v1.2.3`, `qwen38-flash-climb-v1.2.3`, `quality-hook`, `quality-hook-v1.2.3` | The other starting points measured, and the logprob hooks alone |
| `main` | TensorFold's own |

## Licences

TensorFold is under its own licences (`LICENSE`, `NOTICE`, `LICENSES/`). The recipe's patches are Mia AI Lab's, under the MIT License (`LICENSES/MiaAI-Lab-MIT.txt`, `NOTICE-recipe`). [MODIFICATIONS.md](MODIFICATIONS.md) lists every file this fork changes.

---

*TensorFold's own README follows.*

<p align="center">
  <a href="https://ko-fi.com/ashxhart">Help Support TensorFold</a> ·
  <a href="https://x.com/tensorfold_dev">@tensorfold_dev on X</a>
</p>

<p align="center">
  <img src="assets/tensorfold-logo.png" alt="TensorFold logo" width="160">
</p>

# TensorFold

TensorFold serves language models from a Zig binary on Apple Silicon and NVIDIA GPUs.
The engine reads checkpoints, tokenizes requests and runs Metal or CUDA kernels directly.
Serving needs no Python or MLX installation.

Building with a coding agent? Have it load the [contributor skill](docs/recipes/SKILL.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md#contributing-with-agents).

## Quick start

Start with Qwen3.5-2B, a small 4-bit checkpoint. The commands below download its pinned revision, then serve it as
`local-model`. Model weights have their own licenses.

### Mac with Apple Silicon

Install with Homebrew, then start the server:

```sh
brew install ashhart/tensorfold/tensorfold
tensorfold pull mlx-community/Qwen3.5-2B-MLX-4bit@93760be4f1f69842a46bc13dbdc0f19e291392a3
tensorfold serve mlx-community/Qwen3.5-2B-MLX-4bit --name local-model --context 8192 --no-thinking
```

### Linux with an NVIDIA GPU

Needs glibc 2.28 or newer and NVIDIA driver R580 or newer (CUDA 13.0). The [run guide](docs/run-guide.md#platform-setup)
lists the archive's requirements; Windows has [its own guide](docs/WINDOWS.md).

```sh
V=1.3.6
case "$(uname -m)" in
  aarch64|arm64) PLATFORM=linux-aarch64 ;;
  x86_64) PLATFORM=linux-x86_64 ;;
  *) echo 'No release archive for this CPU' >&2; exit 1 ;;
esac
curl -fLO "https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$PLATFORM.tar.gz"
curl -fLO "https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$PLATFORM.tar.gz.sha256"
sha256sum -c "tensorfold-$V-$PLATFORM.tar.gz.sha256"
tar -xzf "tensorfold-$V-$PLATFORM.tar.gz"
export PATH="$PWD/tensorfold-$V-$PLATFORM/bin:$PATH"
tensorfold() { command tensorfold-native "$@"; }
tensorfold pull mlx-community/Qwen3.5-2B-MLX-4bit@93760be4f1f69842a46bc13dbdc0f19e291392a3
tensorfold serve mlx-community/Qwen3.5-2B-MLX-4bit --name local-model --context 8192 --no-thinking
```

### Send a request

Leave the server running. In another terminal, on either platform:

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":128,"temperature":0}'
```

The API also serves completions, Responses and Anthropic Messages. `/v1/models` lists the served name.

To talk to a model in the terminal in one command, `tensorfold chat MODEL` starts the server itself, streams each
reply and stops the server when the chat ends; `/help` lists the chat's commands, and `/bye` or Ctrl-D ends it:

```sh
tensorfold chat mlx-community/Qwen3.5-2B-MLX-4bit
```

With the server above still running, `tensorfold chat --url http://127.0.0.1:8080` chats with it instead, and
`echo "Say hello." | tensorfold chat --url http://127.0.0.1:8080` prints one reply for a script.
See [the chat command](docs/chat.md) for its flags and the serve flags it passes on.

## Docs

- [Run guide](docs/run-guide.md): platform setup, requests, parallel requests, exact decoding, context compaction,
  Cortheon mode, every serve flag, the Mac app and TensorFold Starlight.
- [Supported models](docs/supported-models.md): which checkpoints run on which machines, models on disk and model discovery.
- [Living Weights (experimental)](docs/living-weights.md): teach a running model new facts in its own weights.
- [Installation runbook](RUNBOOK.md): macOS and CUDA installation, paired Metal serving and troubleshooting.
- [Windows](docs/WINDOWS.md), [TensorFold Web](docs/web.md) and [the Mac app](app/README.md).
- [API](docs/api.md), [Cortheon mode](docs/cortheon.md) and [known issues](docs/known-issues.md).
- [Claude Code](docs/claude-code.md): point it at a local server, name its model, and keep its prompt prefix cacheable.
- [Evaluating TensorFold](docs/evaluating.md) and [community benchmarks](docs/community-benchmarks.md).
- [Usable memory profiles](docs/memory-profiling.md): how to record applied budgets, context, cache state and process peaks.
- [Contributing](CONTRIBUTING.md): ATC and agents, builds, tests and the exactness and performance gates.
- [Changes](CHANGELOG.md), [1.0.0 release notes](docs/release-notes-1.0.0.md) and [the Zig engine preview](docs/zig-preview.md).
- TensorFold is Apache-2.0: [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [SECURITY.md](SECURITY.md).

## Contributors

Thank you to everyone who has sent TensorFold a pull request, a measurement or a bug report:

[@0mao0](https://github.com/0mao0),
[@321sssrt-bit](https://github.com/321sssrt-bit),
[@AbrahamCete](https://github.com/AbrahamCete),
[@aditya1503](https://github.com/aditya1503),
[@AdrianBinDC](https://github.com/AdrianBinDC),
[@ajensenwaud](https://github.com/ajensenwaud),
[@akol1](https://github.com/akol1),
[@alenperic](https://github.com/alenperic),
[@Alexbob0](https://github.com/Alexbob0),
[@alexderz](https://github.com/alexderz),
[@anvilsong](https://github.com/anvilsong),
[@Arminova](https://github.com/Arminova),
[@b-ostrov](https://github.com/b-ostrov),
[@BadAd84](https://github.com/BadAd84),
[@barelyworkingcode](https://github.com/barelyworkingcode),
[@Benjamin-Wegener](https://github.com/Benjamin-Wegener),
[@benthecarman](https://github.com/benthecarman),
[@benwilson](https://github.com/benwilson),
[@BHCC2025](https://github.com/BHCC2025),
[@Bizuayeu](https://github.com/Bizuayeu),
[@BlivionIaG](https://github.com/BlivionIaG),
[@BobClawblaw](https://github.com/BobClawblaw),
[@borodach23](https://github.com/borodach23),
[@Boscoeuk](https://github.com/Boscoeuk),
[@boxabirds](https://github.com/boxabirds),
[@brandonmmusic-max](https://github.com/brandonmmusic-max),
[@bunnyfu](https://github.com/bunnyfu),
[@CanadaApollo6](https://github.com/CanadaApollo6),
[@CerebralCoding](https://github.com/CerebralCoding),
[@cesarswong](https://github.com/cesarswong),
[@chadhurley25075-png](https://github.com/chadhurley25075-png),
[@chaog992](https://github.com/chaog992),
[@Charlie-Louis](https://github.com/Charlie-Louis),
[@Chedrian07](https://github.com/Chedrian07),
[@chris247474](https://github.com/chris247474),
[@christrade215](https://github.com/christrade215),
[@crescit](https://github.com/crescit),
[@cshintov](https://github.com/cshintov),
[@cwschroeder](https://github.com/cwschroeder),
[@DakotaTexas](https://github.com/DakotaTexas),
[@danyo1399](https://github.com/danyo1399),
[@Deesha08](https://github.com/Deesha08),
[@Defilan](https://github.com/Defilan),
[@DevRico003](https://github.com/DevRico003),
[@di37](https://github.com/di37),
[@diwakergupta](https://github.com/diwakergupta),
[@drowzeys](https://github.com/drowzeys),
[@easthambuilds](https://github.com/easthambuilds),
[@ecohash-co](https://github.com/ecohash-co),
[@edurdias](https://github.com/edurdias),
[@eleqtrizit](https://github.com/eleqtrizit),
[@ericlsimplifi](https://github.com/ericlsimplifi),
[@EugeneClaw](https://github.com/EugeneClaw),
[@fche](https://github.com/fche),
[@feni6](https://github.com/feni6),
[@florianbrede-ayet](https://github.com/florianbrede-ayet),
[@gbgbgbg](https://github.com/gbgbgbg),
[@GDACONSULT](https://github.com/GDACONSULT),
[@gecobattya](https://github.com/gecobattya),
[@gilby](https://github.com/gilby),
[@Gogo6969](https://github.com/Gogo6969),
[@gprot42](https://github.com/gprot42),
[@GraithSecurity](https://github.com/GraithSecurity),
[@grantoverton](https://github.com/grantoverton),
[@grearjake-star](https://github.com/grearjake-star),
[@greatyingzi](https://github.com/greatyingzi),
[@GustavBlack](https://github.com/GustavBlack),
[@harrisonfriia](https://github.com/harrisonfriia),
[@haxudev](https://github.com/haxudev),
[@heitke](https://github.com/heitke),
[@hichaiuse](https://github.com/hichaiuse),
[@ivanfioravanti](https://github.com/ivanfioravanti),
[@jasontitus](https://github.com/jasontitus),
[@javierbits](https://github.com/javierbits),
[@jayleaton](https://github.com/jayleaton),
[@jeffpeng3](https://github.com/jeffpeng3),
[@jeidbugs404](https://github.com/jeidbugs404),
[@Jenpo](https://github.com/Jenpo),
[@jerryfane](https://github.com/jerryfane),
[@jetnet](https://github.com/jetnet),
[@jishnuvenugopal](https://github.com/jishnuvenugopal),
[@jkuepker](https://github.com/jkuepker),
[@joeynyc](https://github.com/joeynyc),
[@johnymoo](https://github.com/johnymoo),
[@JordiPosthumus](https://github.com/JordiPosthumus),
[@joshuaswarren](https://github.com/joshuaswarren),
[@JRaxworthy](https://github.com/JRaxworthy),
[@jrb-ai](https://github.com/jrb-ai),
[@jschmied](https://github.com/jschmied),
[@juliankang4](https://github.com/juliankang4),
[@justincasey](https://github.com/justincasey),
[@kelchm](https://github.com/kelchm),
[@kieranscotney](https://github.com/kieranscotney),
[@kingjamez](https://github.com/kingjamez),
[@kky42](https://github.com/kky42),
[@laudney](https://github.com/laudney),
[@lcgutierrez](https://github.com/lcgutierrez),
[@LECYWZA](https://github.com/LECYWZA),
[@lijian1999](https://github.com/lijian1999),
[@liumorrisclaw](https://github.com/liumorrisclaw),
[@LXD-8](https://github.com/LXD-8),
[@m-naoki-m](https://github.com/m-naoki-m),
[@mapamalu](https://github.com/mapamalu),
[@mcclanahanaman](https://github.com/mcclanahanaman),
[@MESevenJourney](https://github.com/MESevenJourney),
[@mgoldwasser](https://github.com/mgoldwasser),
[@MiaAI-Lab](https://github.com/MiaAI-Lab),
[@mikolaj92](https://github.com/mikolaj92),
[@millaguie](https://github.com/millaguie),
[@Mirrdhyn](https://github.com/Mirrdhyn),
[@Moutonc](https://github.com/Moutonc),
[@MovieMaker93](https://github.com/MovieMaker93),
[@mrpmorris](https://github.com/mrpmorris),
[@mrv777](https://github.com/mrv777),
[@MV10](https://github.com/MV10),
[@NeoAiLabs](https://github.com/NeoAiLabs),
[@Nipale-ai](https://github.com/Nipale-ai),
[@nmcbride](https://github.com/nmcbride),
[@nood-co1](https://github.com/nood-co1),
[@nullburn](https://github.com/nullburn),
[@olexale](https://github.com/olexale),
[@omar16100](https://github.com/omar16100),
[@optimisme](https://github.com/optimisme),
[@otarkhan](https://github.com/otarkhan),
[@outcastofmusic](https://github.com/outcastofmusic),
[@paragontasx](https://github.com/paragontasx),
[@peacockesq](https://github.com/peacockesq),
[@philip-pentatonic](https://github.com/philip-pentatonic),
[@plotarmordev](https://github.com/plotarmordev),
[@pmeenan](https://github.com/pmeenan),
[@ppardus](https://github.com/ppardus),
[@pulseandthread](https://github.com/pulseandthread),
[@quigles1977](https://github.com/quigles1977),
[@rafafortes](https://github.com/rafafortes),
[@raymondkpwong](https://github.com/raymondkpwong),
[@robertpitt](https://github.com/robertpitt),
[@rootsbymenda](https://github.com/rootsbymenda),
[@RoscoeTT](https://github.com/RoscoeTT),
[@RS91Dev](https://github.com/RS91Dev),
[@russellmm](https://github.com/russellmm),
[@salmanarshad321](https://github.com/salmanarshad321),
[@samwang0041-star](https://github.com/samwang0041-star),
[@sanjaibalajee](https://github.com/sanjaibalajee),
[@satindergrewal](https://github.com/satindergrewal),
[@scottleimroth](https://github.com/scottleimroth),
[@sethforprivacy](https://github.com/sethforprivacy),
[@sfxnz](https://github.com/sfxnz),
[@shantanugoel](https://github.com/shantanugoel),
[@simon-lin88](https://github.com/simon-lin88),
[@simonmd](https://github.com/simonmd),
[@spenchey](https://github.com/spenchey),
[@squarrier](https://github.com/squarrier),
[@ss-cong](https://github.com/ss-cong),
[@Stephane-Eden](https://github.com/Stephane-Eden),
[@styles01](https://github.com/styles01),
[@SvangenStudios](https://github.com/SvangenStudios),
[@swbiggart](https://github.com/swbiggart),
[@SxMShaDoW](https://github.com/SxMShaDoW),
[@sxuff](https://github.com/sxuff),
[@taussoe](https://github.com/taussoe),
[@tfolkman](https://github.com/tfolkman),
[@ThinkOffApp](https://github.com/ThinkOffApp),
[@ThomasHalwax](https://github.com/ThomasHalwax),
[@Thotheris](https://github.com/Thotheris),
[@tinyapps](https://github.com/tinyapps),
[@tolewis](https://github.com/tolewis),
[@tomByrer](https://github.com/tomByrer),
[@tonydehnke](https://github.com/tonydehnke),
[@tournierjc](https://github.com/tournierjc),
[@tovereast](https://github.com/tovereast),
[@tpischke](https://github.com/tpischke),
[@urtho](https://github.com/urtho),
[@valacroix](https://github.com/valacroix),
[@vcruz305](https://github.com/vcruz305),
[@vinicius-symetrix](https://github.com/vinicius-symetrix),
[@wojo](https://github.com/wojo),
[@xjqx2z](https://github.com/xjqx2z),
[@yguanrong](https://github.com/yguanrong),
[@Yuepixel](https://github.com/Yuepixel),
[@YvesLaRose](https://github.com/YvesLaRose),
[@ZackSample](https://github.com/ZackSample),
[@zweck](https://github.com/zweck).

[docs/credits.md](docs/credits.md) names whose Python engine work each part of the native engine carries.
