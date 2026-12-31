<p align="center">
  <img src="assets/logo.svg" alt="tinyLM logo" width="55%">
</p>

<p align="center">
  <img
    src="https://img.shields.io/badge/K-ngn%2Fk-blue?style=flat-square"
    alt="K, ngn/k dialect"
  />
  <img
    src="https://img.shields.io/badge/code-264%20characters-blue?style=flat-square"
    alt="264 characters of code"
  />
  <a href="https://github.com/cumminsjames/tinyLM/blob/main/LICENSE">
    <img
      src="https://img.shields.io/github/license/cumminsjames/tinyLM?style=flat-square"
      alt="Apache-2.0 License"
    />
  </a>
</p>

**tinyLM** is a complete language model in [264 characters of K](tinylm.k). It learns from any text file in seconds, then continues whatever you type.

## Contents

- [Introduction](#introduction)
- [Getting started](#getting-started)
  - [Training texts](#training-texts)
  - [Using your own text](#using-your-own-text)
- [Why K?](#why-k)
- [How the code works](#how-the-code-works)
  - [The idea](#the-idea)
  - [Reading K](#reading-k)
  - [Line 1: making keys](#line-1-making-keys)
  - [Line 2: the four memories](#line-2-the-four-memories)
  - [Line 3: training](#line-3-training)
  - [Line 4: the alphabet](#line-4-the-alphabet)
  - [Line 5: the chat loop](#line-5-the-chat-loop)
- [License](#license)

## Introduction

tinyLM writes one character at a time, like a very small ChatGPT, but without a neural network. It counts which characters followed which contexts in its training text, and uses those counts to guess what comes next. Trained on Shakespeare, it writes like this, where the text after each `>` was typed by me and the rest is the model:

```
> ROMEO:
Ay, and made the false the father souls of his proud adverse to make this self-affolds thing; all to her.

> JULIET:
Well, we shall shall have your bear it as the fair or windows thee to-nigh.
```

It picks up spelling, layout and style, but not meaning. It also continues your text instead of answering it, so `KING HENRY:` works better than a question.

For its size, it predicts well. On nanoGPT's Tiny Shakespeare benchmark (train on the first 90% of the text, predict the last 10%, see at most 256 characters), the same model scores a loss of **1.4630**, where lower is better. [nanoGPT](https://github.com/karpathy/nanoGPT) reports 1.4697 for its small Transformer, after about 3 minutes of training on an A100 GPU. tinyLM trains in about 8 seconds on an Apple M2.

## Getting started

You need `git`, `make` and a C compiler. Download tinyLM, then build [ngn/k](https://codeberg.org/ngn/k), the version of K it is written for:

```sh
git clone https://github.com/cumminsjames/tinyLM
cd tinyLM
git clone https://codeberg.org/ngn/k ngn-k
git -C ngn-k checkout b9eeb91
make -C ngn-k k
```

Then pick a training text and run it:

```sh
ngn-k/k tinylm.k data/shakespeare.txt
```

When training is done, a `>` appears. Type the start of some text and press Return, and the model continues it on the same line. It stops at the first blank line it writes, then waits for your next prompt. Each prompt is separate, so it doesn't remember earlier ones. Press Ctrl-D to quit, or Ctrl-C to cut off a reply that runs on, which also quits.

I tested this on macOS with an Apple M2. ngn/k is no longer supported by its author, which is why the commands above use a fixed version. There is a [maintained fork](https://codeberg.org/growler/k) that I haven't tested.

### Training texts

| File | Text | Size | Training time |
|---|---|---|---|
| `data/shakespeare.txt` | [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) | 1.1 MB | 8 s |
| `data/sherlock.txt` | [*The Adventures of Sherlock Holmes*](https://www.gutenberg.org/ebooks/1661) | 0.6 MB | 4 s |
| `data/alice.txt` | [*Alice's Adventures in Wonderland*](https://www.gutenberg.org/ebooks/11) | 0.2 MB | 1 s |

Shakespeare is an exact copy of its source. The two books are identical to Project Gutenberg's plain text files, except that Windows line endings have been changed to plain ones, so that tinyLM can see the blank lines. Memory use is about 0.5 GB for Shakespeare, and grows with the size of the text.

### Using your own text

Any text file works, as long as it has **a blank line after each example**. An example is whatever you'd like one reply to be: a speech, a paragraph, a message, a recipe. The blank line is how the model learns where a reply should end. Without blank lines, it never learns to stop.

If your file has one example per line, this adds a blank line after each:

```sh
sed G mytext.txt > ready.txt
```

If your file comes from Windows, its line endings hide the blank lines. This fixes them:

```sh
tr -d '\r' < mytext.txt > ready.txt
```

Bigger texts give better writing. Around 1 MB is a good size.

## Why K?

I wanted the shortest language model I could write that is still fast. Those two goals usually pull in opposite directions, but not in K. It is an **array language**, so its operations are inherently vectorized: they work on a whole array at once. In `99*x`, `x` can be a single number or a million of them. There is no loop to write, which keeps the code short, and no loop for the interpreter to step through, which keeps it fast. Most of the training here is a handful of symbols, each working on the entire text.

I also think K is beautiful. Every symbol matters, and an algorithm that fills a page elsewhere fits on one line, where you can see all of it at once.

Finally, K has a long history in finance, which connects it to my other projects, [microECN](https://github.com/cumminsjames/microECN) and [nanoPoker](https://github.com/cumminsjames/nanoPoker). [Arthur Whitney](https://en.wikipedia.org/wiki/Arthur_Whitney_(computer_scientist)) created K after writing the array language A+ at Morgan Stanley. K [first appeared in 1993](https://en.wikipedia.org/wiki/K_(programming_language)) and was sold by Kx Systems. It became the foundation of kdb+ and its language q, which are widely used to analyze market data.

K descends from APL, but replaces APL's special symbols with ordinary keyboard ones. There are several dialects. This one is ngn/k, which is small, open source and quick to build.

## How the code works

This is the whole program. `␛` stands for the Escape character, which is invisible, so run [the file](tinylm.k) instead of copying this text:

```
g:{:':r+99*x}
h:{i::!#x;(7 g\x;4 g\x;3 g\_%i-|\i*10=r::x;4{g x@|\i*~r}\r::{(y>64)*y+x*x}\x)}
T:{|i{r F@=x F:*'.=1_g y}':|x}'h 0+t:1:*x`prng@0
A:?t
{`1:"> ";#Q::0:`}{{20-/-2#x}{x,a`1:a:A@1#>(?#A)*/%%A{(+/'A=\:y)+x*(#?y)%+/x}//:T@''*''|''h x,"^"}/*Q`1:"␛M> ",*Q}/0;
```

### The idea

To guess the next character, look at the characters just before it, called the **context**, and ask what followed that same context in the training text. A long context such as `My lo` gives a precise answer, but may never have been seen. A short one such as `o` has been seen thousands of times, but says little. So the model starts with a guess from the shortest context, and lets each longer one refine it.

It does this four times, with four **memories** that describe the context in different ways:

1. The last 1 to 7 characters.
2. The last 1 to 4 characters.
3. How far along the line we are, with the last 0 to 3 characters.
4. The word being written, with up to 3 words before it.

Each memory gives every character a score. The four scores are multiplied together, so a character does well only if all four memories like it. The program picks one with some randomness, prints it, adds it to the text and starts again.

<p align="center">
  <img src="assets/idea.svg" alt="The text KING HENRY: My lo goes to the four memories. Each gives its chances for the next character, and all four put r first. Combined, r has 87% and v has 10%, so the most likely next text is My lor." width="100%">
</p>

These are the real numbers after training on Shakespeare, for five of the possible characters. `↵` is a new line and `_` is a space. The choice is mostly between "My lord" and "My love". Because of the randomness, `r` is the most likely pick, but not a certain one.

### Reading K

A few rules are enough to follow the code:

- **Read from right to left.** There is no operator precedence, so `2*3+4` is 14.
- **Symbols change meaning** with the number of arguments. `x-y` subtracts, and `-x` negates.
- **`{...}` is a function.** Its arguments are called `x` and `y`.
- **`:` assigns**, and `::` assigns a variable that is visible everywhere.
- **`f'` applies `f` to each item**, and `f''` goes two levels deep.
- **`f/` repeats and keeps the last result**, and `f\` keeps every result along the way. `+/1 2 3 4` is `10`, and `|\0 2 0 5 0` is `0 2 2 5 5`, because `|` is maximum.
- **Characters are numbers.** A newline is 10, and letters start at 65.

The tables below cover every character of the program. The pieces are listed from left to right, as you see them, although K runs each line from right to left.

### Line 1: making keys

The model needs to look up contexts quickly, so it turns each one into a single number, called a **key**. `g` takes the keys for one context length and makes the keys for contexts one character longer.

| Code | What it does |
|---|---|
| `g:` | Name this function `g`. |
| `{` | Start the function. `x` is a list of keys, one for each position in the text. |
| `:':` | Shift everything one place to the right. |
| `r+` | Add the character at each position. `r` holds the text as numbers. |
| `99*x` | Multiply every key by 99, to make room for the new character. |
| `}` | End the function. |

For the text `the cat`, `r` is `116 104 101 32 99 97 116`. Starting from `r` itself, `g` gives:

```
0N 11600 10400 10100 3200 9900 9700
```

The shift is essential. The key at each position must describe only what came *before* it, because the character there is the one we want to predict. The first position has nothing before it, so it gets `0N`, K's missing value.

Two different contexts can occasionally get the same key. This is rare enough not to matter, and 99 is the largest multiplier with two digits.

### Line 2: the four memories

`h` takes a text and returns the four memories. Each is a list of context lengths, from shortest to longest, with one key for every position in the text.

The first three memories use `g` directly, and differ only in their starting keys. The third starts from the distance to the last newline. Its square root is rounded down, so that nearby distances count as the same.

The fourth is about words. It first gives every position a number for the word so far, which goes back to 0 at anything that isn't a letter. It then changes `r` from characters to these word numbers, so that `g` adds words instead of characters. To step back a word, it looks up the last position that wasn't a letter.

| Code | What it does |
|---|---|
| `h:` | Name this function `h`. |
| `{` | Start the function. `x` is the text. |
| `i::` | Save the next result as `i`. |
| `!#x` | `#x` is the length of the text, and `!` counts up to it: `0 1 2 3 ...`, the position of every character. |
| `;` | End of this step. |
| `(` | Start the list of four memories. K builds it from right to left, so the fourth is made first. |
| `7 g\x` | **Memory 1.** Apply `g` 7 times starting from the text, keeping every result: contexts of 0 to 7 characters. |
| `;` | Next memory. |
| `4 g\x` | **Memory 2.** The same, up to 4 characters. |
| `;` | Next memory. |
| `3 g\` | **Memory 3.** The same, up to 3 characters, but starting from the distances worked out by the pieces that follow. |
| `_%` | `%` with one argument is square root, and `_` rounds down. |
| `i-` | Subtract from the current position, which gives the distance since the last newline. |
| `\|\` | Running maximum, which carries the position of the latest newline forward. |
| `i*` | Multiply by the position: the position where there is a newline, 0 elsewhere. |
| `10=` | 1 where the character is a newline, 0 elsewhere. |
| `r::` | Set `r` to the text, for `g` to use. This runs after the fourth memory is done with `r`. |
| `x` | The text. |
| `;` | Next memory. |
| `4{` | **Memory 4.** Start a function that will be applied 4 times. |
| `g ` | Add the word so far to the key found by the next pieces. |
| `x@` | Take the keys at these positions: |
| `\|\i*~r` | the last position that wasn't a letter. `~r` is 1 where the word number is 0, and the rest works as it did for newlines. |
| `}\` | End the function, and keep every result. |
| `r::` | Set `r` to the word numbers, which are also the starting keys. |
| `{` | Start a function that reads the text one character at a time. `x` is the word number so far, and `y` is the next character. |
| `(y>64)*` | Multiply by 1 for a letter, or 0 for anything else, which starts a new word. |
| `y+` | Add the character |
| `x*x` | to the square of the number so far. |
| `}\` | End the function, and run it along the text, keeping every result. |
| `x` | The text. |
| `)` | End the list. |
| `}` | End the function. |

For example, in the text `to be` the word numbers are `116 13567 0 98 9705`. The space gives 0, and each word gets its own number.

A few symbols such as `_` also have codes above 64, so they count as letters. Accented letters don't, because K sees them as negative numbers.

### Line 3: training

This line reads the training file, and builds a table for every context length in every memory. Looking up a key in a table gives the characters that followed that context.

There is one twist. If every occurrence counted, common phrases would swamp the short contexts. In English, `Francisco` is a common word, but it nearly always follows `San`, so it is a poor guess anywhere else. The longest contexts therefore count every occurrence, while each shorter one counts a character only **once for every different longer context** it appeared in. This idea is known as Kneser-Ney smoothing.

| Code | What it does |
|---|---|
| `T:` | Save the tables as `T`. |
| `{` | Start a function for one memory. `x` is its list of context lengths. |
| `\|` | Put the finished tables back in order, from shortest to longest. |
| `i` | The starting point: before the longest context comes `i`, which is different at every position. This is what makes the longest contexts count every occurrence. |
| `{` | Start a function for one context length. `x` is its keys, and `y` is the keys one length longer. |
| `r F@` | Turn positions into characters. `F@` finds the position in the text, and `r` gives the character there. |
| `=` | Group: for each different key, list the places where it occurs. This is the lookup table. |
| `x ` | The keys for this length, at the positions |
| `F:` | saved as `F`, which are |
| `*'` | the first of each group. |
| `.` | Take the groups without their labels. |
| `=` | Group equal values together: each group is one longer context with one following character. |
| `1_` | Drop the first value, which undoes the shift made by `g`. |
| `g y` | Combine each longer key with the character that followed it. |
| `}` | End the inner function. |
| `':` | Apply it to each context length together with the one before it in the list. |
| `\|x` | The context lengths in reverse, from longest to shortest. |
| `}` | End the outer function. |
| `'` | Do this for each of the four memories. |
| `h ` | Make the four memories from |
| `0+` | the text as numbers. Adding 0 turns characters into numbers. |
| `t:` | Save the text as `t`. |
| `1:` | Read the file named by |
| `*x` | the first argument on the command line. |
| `` `prng@0 `` | Seed the random numbers from the clock, so that every run is different. |

The seed has nothing to do with the rest of the line. It sits there because it gives back an empty value, and indexing `x` with that returns `x` unchanged. That saves a separate line.

### Line 4: the alphabet

| Code | What it does |
|---|---|
| `A:` | Save as `A` |
| `?t` | the different characters in the training text. |

The model can only write characters that it has seen. Tiny Shakespeare has 65.

### Line 5: the chat loop

This line does everything you see: it asks for a prompt, writes the reply and repeats.

The heart of it is how one context length refines the guess from the shorter one before it. If $p$ is the guess so far, $v$ counts how often each character followed this context, and $d$ is the number of different characters that did, then the new guess is

$$v + d \cdot \frac{p}{\sum p}$$

So $d$ decides how much the old guess matters. If a context was followed by many different characters, it is hard to predict, and the shorter contexts keep more of a say. Suppose the alphabet is `abc`, the guess so far is `2 1 1`, and this context was followed by `a`, `a` and `b`. Then $v$ is `2 1 0` and $d$ is 2, and the new guess is `3 1.5 0.5`. The `c` stays possible, although it never appeared here.

If a context was never seen, the lookup gives missing values. They match no character, so $v$ is 0 everywhere, and $d$ is 1. The old guess passes through with its proportions unchanged.

Here is Memory 1 doing this for the same example, with one row for each context length:

<p align="center">
  <img src="assets/refine.svg" alt="Memory 1's guess for what follows My lo, from a context of 1 character to 7. With short contexts, many characters are about equally likely. The share for r grows from 6% to 97% as the context gets longer." width="100%">
</p>

| Code | What it does |
|---|---|
| `{` | Start the test that decides whether to keep going. |
| `` `1:"> " `` | Print `> `. |
| `;` | End of this step. |
| `#` | Count the lines read: 1 after you press Return, even if the line is empty, and 0 after Ctrl-D. The program ends at 0. |
| `Q::` | Save them as `Q`. |
| `` 0:` `` | Read what you type. |
| `}` | End the test. |
| `{` | Start the function that writes one reply. |
| `{` | Start the test for whether the reply is finished. |
| `20-/` | Start from 20 and subtract |
| `-2#x` | the last two characters. Two newlines are 10 each, which gives 0 and stops the reply. |
| `}` | End the test. |
| `{` | Start the function that writes one character. `x` is all the text so far. |
| `x,` | Add to the text |
| `a` | the new character, once the next pieces have printed it. |
| `` `1: `` | Print it immediately, which is what makes the output live. |
| `a:` | Save it as `a`. |
| `A@` | Look up the character in the alphabet. |
| `1#>` | `>` sorts the scores from high to low and gives their positions, and `1#` keeps the first: the winner. |
| `(?#A)*/` | Multiply the four memories' scores together, along with a random number between 0 and 1 for each character. |
| `%%` | Take the square root twice, which is the fourth root. This stops four memories that agree from being far too sure of themselves. |
| `A{` | Start the function that refines the guess. `x` is the guess so far, and `y` is the characters that followed this context. The first guess is `A` itself, a rough stand-in that later steps mostly replace. |
| `(` | Group the counting together. |
| `+/'` | Add up each row, which counts the matches: this is $v$. |
| `A=\:y` | Compare every character of the alphabet with everything in `y`. |
| `)` | End the group. |
| `+` | Add the old guess, scaled: |
| `x*` | the guess so far, times |
| `(#?y)` | the number of different characters in `y`, which is $d$, |
| `%` | divided by |
| `+/x` | the total of the guess so far. |
| `}/` | End the function, and run it from the shortest context to the longest. |
| `/:` | Do this for each memory. |
| `T@''` | Look up every key in its own table. |
| `*''` | Take the first of each, |
| `\|''` | after reversing them. Together, these take the last key, which describes the end of the text. |
| `h ` | Make the keys for |
| `x,"^"` | the text so far, plus a stand-in for the character we want. |
| `}` | End the function that writes one character. |
| `/` | Repeat it until the test says stop, starting from |
| `*Q` | your prompt, the first line in `Q`. |
| `` `1: `` | Before starting, print |
| `"␛M> ",*Q` | your prompt again, over the top of itself. Escape followed by `M` moves the cursor up a line, which hides the new line made by the Return key. |
| `}` | End the function that writes one reply. |
| `/0` | Repeat the whole thing until Ctrl-D. The 0 is a starting value that is never used. |
| `;` | Stop K from printing the last reply again when the program ends. |

Some details are worth a closer look:

- **The stand-in.** Keys describe what comes *before* a position, so predicting the next character needs a position for it to go in. `"^"` holds that place. Any symbol would do, but a rare one is best, because the shortest contexts do look at it.
- **Printing in the middle.** `` a`1:a:... `` prints `a` and then gives back `a`. Printing returns an empty value, and indexing with that changes nothing. The random seed in line 3 and the prompt here use the same trick.
- **The randomness.** Always choosing the best score would give the same reply every time, and tends to get stuck repeating itself. Multiplying by random numbers lets a close second win sometimes, while an unlikely character almost never does.
- **Long prompts.** The cursor moves up only one line, so if your prompt is wider than the window, the first part of it appears twice. The reply isn't affected.

The five line breaks bring the total to 264 characters.

## License

Apache-2.0 — see [LICENSE](LICENSE). This covers the code, not the training texts, which come from the sources linked above. The two books keep [Project Gutenberg's own license](https://www.gutenberg.org/policy/license.html), included at the end of each file.
