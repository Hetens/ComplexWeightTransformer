# My complex-weight transformer's 2× win was mostly my baseline's training

**TL;DR.** I gave a transformer complex-valued weights, hoping it would learn RoPE-style position
rotations by itself. On sequence reversal it scored 0.86 on longer-than-training inputs where an ordinary
transformer with about the same parameter count scored 0.41. Most of that gap came from how I trained the
ordinary baseline: giving it its own learning rate, or initializing it at the complex layers' weight scale,
each closes most of the gap, and with the right learning rate, longer training closes the rest. Complex
numbers weren't needed for what's left, and I found no RoPE-like rotations in the weights.

*Epistemic status: a small study on toy tasks (models of 1.5M–25M parameters, generally five training
seeds per model, plus a five-seed replication of the four key models). I'm confident that my original
comparison greatly overstated the advantage, and that complex arithmetic isn't what produced it. Against a
learning-rate-tuned ordinary model with PyTorch's default initialization, a smaller advantage replicates at
10k training steps (and disappears with 3× longer training); against one with the complex-style initialization, any remaining advantage is too small
to measure with ten seeds. The "clock" results describe averages of hidden states and how sensitive models
are to artificial edits; they don't explain how the models compute position. Code, every
run's numbers, and an in-browser demo are linked at the end.*

**Why you might care even if you don't care about complex numbers:** this is a worked example of a new
architecture "winning" because of how its baseline was trained. One shared learning rate plus a different
default weight initialization produced a 2× gap. The same trap is easy to fall into whenever a new layer
type comes with its own initialization.

## The question

A transformer's attention compares a *query* vector at one position with a *key* vector at every earlier
position. On its own, that comparison doesn't know where the tokens sit. The most common fix is **RoPE**
(rotary position embeddings): before attention, each query and key is rotated by an angle proportional to
its position. In complex-number terms, that rotation is multiplication by a complex number of size one.

A layer with **complex-valued weights** can do that multiplication natively. So I asked: if you give a
transformer complex weights and *no* positional encoding at all, does it learn RoPE-like rotations by
itself, and does it handle longer inputs better as a result?

## The setup in one minute

**Tasks.** Each example is an input, a separator `|`, and an answer. The model sees the whole input, then
writes the answer one token at a time. Four tasks over a 16-letter alphabet:

| task | input | answer |
|---|---|---|
| copy | P E J G D D | P E J G D D |
| reverse | P E J G D D | D D G J E P |
| sort | P E J G D D | D D E G J P |
| needle | M # P F A D L D H | P (the letter after `#`) |

**Train short, test long.** Training inputs are 6 to 16 letters long (for needle, not counting the `#`). I test on inputs up to 128 letters,
drawn the same way, so length is the only thing that changes. Most numbers below are at length 24, 1.5×
the longest training input, where accuracy is in the interesting middle range. (On `reverse`, the main models are much
weaker by length 32, and by 48 none gets any sequence fully right.)

**Metric.** *Exact match*: the fraction of test examples where the whole answer is right. (Per-token
accuracy can look great while almost no answer is fully correct.)

**Models.** Small decoder-only transformers: 5 blocks, 4 attention heads, no positional encoding unless
stated. I'll call the number of real numbers per position the *width*. The complex model has 160 complex
numbers per position, so width 320, and 3.09M parameters. The main baseline is an ordinary real-valued
transformer with about the **same parameter count**: width 224, 3.02M. Unless stated otherwise, scores are means over 5 training seeds.

I wrote down predictions before each round of experiments. Seven of eight failed (list at the end).

## Finding 1: a big win on one task

Only one task separated the models: **`reverse`**. With every model trained at the same learning rate,
the complex model scored **0.86** at length 24 and the parameter-matched ordinary model **0.41**. Every
complex seed beat every ordinary seed. I found no clear advantage on `copy`, `sort` or `needle` under this shared training recipe.

That 0.86 vs 0.41 was the headline of my first draft.

## Finding 2: the win was mostly my baseline's training

Then, during review, the obvious question came up: had the baseline's learning rate been tuned? It hadn't.
I had used one rate, picked in pilot runs where it suited the complex model. So I changed how the ordinary
model is trained, one thing at a time. Each row is a separate comparison: rows 2 and 3 each change one thing about row
1; rows 4 and 5 add 3× longer training (with the learning-rate schedule stretched to match) to rows 2 and 1.

| ordinary model trained with | steps | ordinary | complex | gap |
|---|---|---|---|---|
| 1. the shared learning rate (2e-3), default init | 10k | 0.41 | 0.86 | 0.45 |
| 2. its own best learning rate (2.5e-4) | 10k | 0.75 | 0.86 | 0.10 (Welch p = 0.03) |
| 3. complex-style init (Gaussian, variance 1/n) | 10k | 0.80 | 0.86 | 0.05 (Welch p = 0.34) |
| 4. its own best learning rate, 3× longer | 30k | 0.88 | 0.88 | 0.01 |
| 5. the shared learning rate, 3× longer | 30k | 0.44 | 0.88 | 0.44 |

*The complex model uses learning rate 2e-3 in every row. Row 5 averages three ordinary-model seeds; the
others average five. Gaps use unrounded means, so they can differ slightly from subtracting the rounded
scores.*

**Bottom line:** the 0.45 gap is mostly a training artifact. A gap of 0.10–0.13 against a tuned ordinary
model with default initialization survives at 10k steps, and it vanishes with 3× longer training.

The figure also shows a block-diagonal model, a real-valued alternative with the same width and parameter
count as the complex model; Finding 3 explains it.

![Exact match against learning rate for the complex model, the block-diagonal model, and the ordinary model with each initialization.](https://raw.githubusercontent.com/Hetens/ComplexWeightTransformer/main/docs/figs/fig_lr.png)

*Exact match on `reverse` at length 24 against learning rate (mean ± one standard deviation over five
seeds). The ordinary model with PyTorch's default initialization (orange, dashed) collapses at the rates
the complex model likes. The same model with the complex layers' initialization scale (green) doesn't, up
to 2e-3.*

**Learning rate.** The ordinary model wants a rate eight times lower. At its own best rate it scores
**0.75**, not 0.41.

**Initialization.** Why does it need such a low rate? PyTorch's default linear-layer initialization gives each weight a
variance of 1/(3n), where n is the number of inputs, so at the start of training each layer's output has
about a third of its input's variance; the standard complex initialization uses 1/n and keeps the variance
the same. When I initialize the linear layers inside the ordinary model's transformer blocks with Gaussian
weights of variance 1/n, it handles high learning rates: 0.78–0.80 from 5e-4 to 2e-3, and 0.80
instead of 0.41 at the shared rate. That large jump is the clear result. Two caveats:

- The remaining gap of 0.05 isn't significant, but five seeds are noisy: its 95% interval runs from −0.08
  to +0.19, which also includes the 0.10 gap of row 2.
- The ordinary model with complex-style initialization still drops at 4e-3 (0.65, where the complex model
  keeps 0.83), so it doesn't share *all* of the complex model's insensitivity to the learning rate.

My guess at the mechanism: Adam's step size is set by the learning rate, not by the size of the weights,
so the same rate moves small weights proportionally more. I haven't tested that, and the change also
switched the weight distribution from uniform to Gaussian, which I didn't separate out.

**A check on new seeds.** I picked those learning rates on the same five seeds and the same score I then
compared, which flatters whoever gains most from tuning. So I trained five *new* seeds of the four key models
at the already-chosen rates. The pattern held: complex 0.85, ordinary with complex-style init 0.82 (gap 0.03,
p = 0.52), ordinary with default init at its best rate 0.72 (gap 0.13, p = 0.004). So a tuned ordinary model
with PyTorch's default initialization really is behind at 10k steps, and most of that gap goes away with the
complex-style initialization.

**Training length.** Trained from scratch for 3× as many steps at its own best rate, the ordinary model
with *default* initialization scores the same as the complex model (row 4). At the shared rate, 3× longer
training doesn't help it at all (row 5). So longer training closes the gap only once the learning rate is
right. (These compare end points of separately scheduled runs, so they don't show *when* during training
either model found its solution.)

If you only try one learning rate, the difference in learning-rate sensitivity alone can manufacture a big
"win".

## Finding 3: complex arithmetic isn't needed

Write a complex vector as its real parts followed by its imaginary parts. A complex weight matrix
W = A + iB then acts on that vector as an ordinary real matrix with a fixed pattern:

```
[ A  -B ]
[ B   A ]
```

So the complex model can be built entirely from real arithmetic: a transformer of width 320 whose weight
matrices are each assembled from two 160×160 blocks. (That's the attention layers; the MLP's matrices are
rectangular in the same way.) It has about the parameter count of a width-224 model but the width of a
width-320 one.

So the real question is whether this particular *pattern* matters. I kept the width (320), the parameters
(3.09M), the initial output scale and the learning rate fixed and only changed how the two blocks are
arranged:

| how each 320×320 matrix is built | complex multiplication pattern? | learning rate | exact match @ 24 |
|---|---|---|---|
| `[[A, -B], [B, A]]` (complex) | yes | 2e-3 | 0.86 |
| `[[A, B], [B, A]]` (split-complex) | no | 2e-3 | 0.85 |
| `[[A, 0], [0, B]]` (block-diagonal) | no | 2e-3 | 0.83 |
| `[[A, 0], [B, A]]` (dual) | no | 2e-3 | 0.75 |
| ordinary (one unconstrained matrix), default init | — | 2.5e-4 | 0.75 |
| ordinary (one unconstrained matrix), complex-style init | — | 2e-3 | 0.80 |

The **block-diagonal** layout is the decisive one. Its two halves never mix inside any linear layer;
they only meet in the attention scores, the normalization and the output. There's no complex
multiplication pattern anywhere, yet it scores about the same as the complex model, with similar
insensitivity to the learning rate (0.79–0.83 from 5e-4 to 4e-3).

Two other checks: the ordinary models use a GELU MLP while the complex ones use ReLU, but ordinary models
with ReLU do *worse* (0.69), so that isn't it. And an ordinary model as wide as the complex one (320, twice
the parameters) scores 0.82, within noise.

## Finding 4: a positional clock in every `reverse` model I probed

This is the part I didn't go looking for.

**The probe.** Feed in many random sequences of the same length and average the hidden state at each
position. That gives one vector per position: think of it as what the model "knows" about position,
averaged over content. (So each point below is an average over many sequences, not one token's hidden
state.) Project those vectors onto their top two principal components and read off each position's angle
around the center, unwrapped so it can go past a full turn. (The plane is fitted separately at each block.) In every `reverse` model I probed, that angle
grows steadily with position by the third block. The path isn't a circle, but I'll call it the **clock**.
The name is just a label for this measurement.

**The clock behaves differently on the input and on the answer.** Because of the causal mask, a token in
the input can only see the tokens before it, so it can't know how long the input will end up being. (I
checked: the input-side averages are the same, up to sampling noise, whether the input has length 16 or
64.) So I looked at the two halves separately:

![The clock on the input (left) and on the answer (right), one line per trained model.](https://raw.githubusercontent.com/Hetens/ComplexWeightTransformer/main/docs/figs/fig_clock_segments.png)

*Measured at the input of the last block, in a plane fitted on whole sequences with input length 16 and
reused at every length. Left: the clock angle at each position of a 64-token input, as a fraction of the
angle at the last position (absolute angles aren't comparable between models, so each curve is scaled to
end at 1); the shaded region is the 16 positions seen in training. Right: the total angle the clock covers
over the answer, at each test length. Filled points are lengths where the answer-side angle is a straight
line (R² ≥ 0.75); hollow points are lengths where it isn't, so their total angle is only nominal. The grey
dashed line is what a fixed angle per token would give.*

- **Input (left): the clock flattens past the training length, in every model.** The angle climbs over
  the 16 positions seen in training (positions 0–15) and then levels off. And not just in this 2-D slice:
  in the full vector of position averages, consecutive positions past the training range are only 10–28%
  as far apart as consecutive positions inside it. On average, positions 16–63 are squeezed together.
- **Answer (right): no fixed angle per token.** Once the model has seen the separator, it can know the
  input length. For the complex model the answer clock stays a straight line, and its total angle *falls*
  (2.4 → 1.7 radians, about 30%) while the answer length quadruples. A clock with a fixed angle per token
  would have quadrupled (grey line). That's consistent with the answer clock tracking *progress through the
  answer* rather than adding a fixed step per token, though I haven't shown that one position decoder works
  across lengths.

**How sensitive each model is to its clock.** At the input of every block after the first, I subtracted
each position's average offset inside the clock plane, and re-scored at the training length. Two caveats
before the numbers: this only touches the *average* positional offset (position can also live in ways the
average doesn't show), and the clock plane holds most of the position-dependent variation in *every* model
(69–99%), so it's a big edit for anyone. The more useful comparison is to subtract the average offsets in
**all the other** position-dependent directions instead. That still isn't an equal-sized edit (it removes
less variance), but it removes every other direction in which the position averages vary:

| model | unedited exact match @ 24 | token accuracy @ 16 after subtracting the clock | token accuracy @ 16 after subtracting all other positional directions |
|---|---|---|---|
| complex | 0.85 | 0.20 | 0.85 |
| block-diagonal | 0.84 | 0.22 | 0.84 |
| ordinary, complex-style init | 0.81 | 0.19 | 0.86 |
| ordinary, default init, best learning rate | 0.75 | 0.35 | 0.69 |
| ordinary, width 224, shared (too high) learning rate | 0.41 | 0.25 | 0.33 |

*Averages over 5 models each. Every model scores 1.00 token accuracy at length 16 before the edit. These checkpoints were retrained for
probing, so their unedited scores differ slightly from the earlier tables. (A width-160 ordinary model at
the shared rate behaves like the last row.)*

The models that generalize well are much more sensitive to subtracting the clock than to subtracting
everything else, and the ordinary model with complex-style initialization shows about the same pattern as
the complex one. So this sensitivity pattern doesn't distinguish complex arithmetic from these real-valued alternatives. The badly trained
ordinary models are hurt about equally either way. (My first draft compared the complex models only against
those badly trained ones, and concluded that "ordinary models don't use the clock". Same mistake, second
appearance.)

Call the gap between the two edits a model's **clock reliance**. Across the 30 models I probed, it
tracks how well the model handles longer inputs:

![Clock reliance against exact match at length 24, one point per trained model.](https://raw.githubusercontent.com/Hetens/ComplexWeightTransformer/main/docs/figs/fig_clock_reliance.png)

*Clock reliance (accuracy after subtracting all other positional directions, minus accuracy after
subtracting the clock) against exact match at length 24. One point per trained model.*

That's a strong correlation (Spearman 0.78), but it mostly separates training setups from each other, so I
read it as "training setups with better length generalization also produce a larger difference between
these two edits", not as proof that the clock causes the generalization.

**Where the models fail.** In `reverse`, the first answer token copies the *last* input token, which on a
long input is far past the training range, exactly where the input clock is squeezed. That's usually where
the errors are: at length 32, accuracy on the first six answer tokens is 0.79 (complex), 0.78 (ordinary,
complex-style init), 0.65 (ordinary, default init, tuned) and 0.39 (badly trained), while on the last five
it's about 0.98 or higher for 28 of the 30 models. The two exceptions fail near the end instead. The good models' input
clocks are just as squeezed as the bad ones'; they just predict the tokens there more accurately.

## A source-aligned attention head doesn't explain it

My next guess was that the good models attend more precisely to the input token they need to copy. That
doesn't hold up. Averaged over sequences, four of the five ordinary models with complex-style init have a
head whose attention peaks on the right token at more than 90% of answer positions (exact match 0.81). So
do four of the five badly trained ordinary models (width 224, shared learning rate), which score only 0.41.
None of the complex models has such a head. So a head like that is neither necessary nor sufficient for
generalizing well. (Averaging over sequences can't rule out retrieval spread across several heads or
depending on content.)

## The original hypothesis: the weight pattern I predicted didn't appear

I predicted that if the complex model learned RoPE in its weights, the angles of its query and key weights
would cluster at particular values, and their eigenvalues would sit near the unit circle (where rotations
live). Neither happened.

- **The angles look uniform, just like at initialization.** For each of 8 trained complex models without
  positional encoding, I took three sets of angles (all weight entries, the largest 25% of entries, and the
  eigenvalues) and ran three standard uniformity tests on each: 72 tests. One came out below p = 0.05;
  chance alone predicts about four.
- **Training moves the eigenvalues away from rotations.** In the main models, the share of eigenvalues
  near the unit circle *falls* from 19% at initialization to 13% after training.

So the signature I predicted didn't appear, but the test could only have caught the crudest version of the
idea. Weights are the same at
every position, so they can't store a position-dependent rotation by themselves; real RoPE rotates the
activations after the weights are applied, and complex models *with* RoPE pass these tests too. The clock
above is where position-dependent structure does show up.

## Three lessons I'd pass on

1. **Tune the baseline's learning rate separately from your method's, and check its initialization.**
   This was the biggest correction in the whole project. One shared learning rate made my baseline look
   half as good as it is, and the reason it hurt so much was a smaller default initialization. It also
   produced a wrong mechanistic claim ("ordinary models don't use the clock").
2. **When a method changes how a layer is parameterized, match width as well as parameter count.** My
   parameter-matched baseline hid the fact that the complex model was secretly 1.4× as wide.
3. **Replace the ingredient you think matters with something simpler.** Without the block-diagonal layout,
   I would have credited complex numbers.

## The eight predictions

H1–H3 were written before the main experiments and H4–H8 before the first follow-up round. The follow-up
predictions entered the public repository together with their results, so the commit history alone
doesn't verify their order.

| | prediction | outcome |
|---|---|---|
| H1 | complex beats ordinary (no positional encoding), averaged over tasks, by more than seed noise | not met: the exact-match gain at 2× training length was 0.03, below seed noise |
| H2 | complex without encoding comes within 3 points of an ordinary model with RoPE at 2× length | met, but only because RoPE collapses |
| H3 | RoPE-like phase structure in the query/key weights | failed |
| H4 | the gain needs complex arithmetic | failed |
| H5 | no ordinary model of any width reaches the gain | failed |
| H6 | the gain appears on every task whose copy offsets don't depend on length | failed |
| H7 | complex holds `needle` to length 1024 while ordinary decays | failed (reversed) |
| H8 | the gain comes from better attention to the source token | failed |

## Limitations

- Toy tasks and small models. Nothing here says anything about natural language.
- The effect appears on one task out of four, and only `reverse` was tuned and probed.
- The only explicit positional encodings I compared are RoPE and a learned absolute embedding.
- Learning rates were picked on the same test metric I report. That favors whichever model gains more from
  tuning, which here is the baseline.
- Five seeds can't show two models are equal, only that I can't tell them apart.
- The clock analyses weren't planned in advance.
- The new-seed check covers only four models, and the 30k-step runs use only two learning rates and no
  ordinary model with complex-style init.
- Some best learning rates sit at the edge of the grid I tried.
- `copy`, `sort` and `needle` were only compared at the shared learning rate, so their "no difference"
  has the same untuned-baseline caveat.

## Open question

**What lets the better models predict tokens at squeezed positions more accurately,** when a source-aligned attention head isn't it?

## Links

- Code, per-run results, and scripts that regenerate the numbers and figures:
  <https://github.com/Hetens/ComplexWeightTransformer>
- Interactive demo, running the trained `reverse` models in your browser:
  <https://web-one-theta-88.vercel.app/>
- Paper: *arXiv link to be added when the listing is public.*
