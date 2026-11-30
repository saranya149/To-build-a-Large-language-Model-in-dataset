# Character-Level Transformer Language Model

A small LLM-style project built with **TensorFlow / Keras**. It reads a text file, learns patterns character by character, and then generates new text from a starting prompt.

---

## 1. What is an LLM?

A **Large Language Model (LLM)** is a neural network trained on text to **predict the next token** (a word or a character). By repeating this prediction again and again, it can write sentences.

ChatGPT, GPT-2 and Claude work on this idea. This project is a **tiny version**: it predicts the next **character** instead of the next word, and uses one Transformer block.

> Example: input `Artifici` -> the model predicts `a` -> then `l` -> and so on.

---

## 2. How It Works (Big Picture)

```
text.txt -> Encode to numbers -> Make sequences -> Embedding
        -> Transformer Block -> Output layer -> Train -> Generate text
```

---

## 3. Step-by-Step Process

| Step | What happens | Meaning |
|------|--------------|---------|
| **1. Load data** | Reads `text.txt` | The model's learning material |
| **2. Vocabulary** | Finds every unique character | Builds the "alphabet" the model knows |
| **3. Encoding** | Converts each character to a number (`a` -> 5) | Neural networks only understand numbers |
| **4. Sequences** | Cuts text into 64-character windows. Input = characters 0-63, Target = characters 1-64 | Teaches "given this, what comes next?" |
| **5. Embedding** | Turns each number into a 128-value vector, and adds position information | Gives each character a meaning and an order |
| **6. Transformer Block** | Attention + feed-forward network | The "brain": understands which earlier characters matter |
| **7. Output layer** | A score for every character in the vocabulary | The model's guess for the next character |
| **8. Training** | Compares the guess with the true character and corrects its weights | The model learns (loss goes down) |
| **9. Save** | Stores `char_transformer.keras` | Reuse the trained model later |
| **10. Generation** | Predicts one character, adds it to the text, and repeats | Writes new text |

---

## 4. Sub-Topics Explained

### Load
The text file is read and converted into numbers. Every character gets a unique ID (`char_to_id`), and `id_to_char` converts the IDs back to text.

### Layers

- **Positional Embedding** - Two lookups added together: the character's meaning and its position (1st, 2nd, 3rd...). Without position, the model cannot tell "ab" from "ba".
- **Multi-Head Attention** - Lets each character look at the characters before it. Several "heads" (4 here) look for different patterns at the same time.
- **Causal Mask** - Blocks the model from seeing future characters, so it cannot cheat during training.
- **Feed-Forward Network** - Two Dense layers that process what attention found.
- **Layer Normalization + Residual (`x + output`)** - Keeps training stable and lets information flow smoothly.
- **Dense Output Layer** - Gives one score per character in the vocabulary.

### Training
- **Loss:** Sparse Categorical Crossentropy - measures how wrong the prediction is.
- **Optimizer:** Adam - adjusts the weights to reduce the loss.
- **Epoch:** One full pass over all the data.

### Generation
- **Temperature:** Low (0.5) = safe, repetitive text. High (1.0+) = creative, random text.
- **Softmax + sampling:** Scores become probabilities, then one character is picked randomly based on them.

---

## 5. Settings You Can Change

| Setting | Default | Effect |
|---------|---------|--------|
| `SEQUENCE_LENGTH` | 64 | How many characters the model sees at once |
| `EMBEDDING_DIM` | 128 | Size of each character's vector |
| `NUM_HEADS` | 4 | Attention heads |
| `FF_DIM` | 256 | Size of the feed-forward layer |
| `EPOCHS` | 5 | More epochs = better learning |
| `BATCH_SIZE` | 32 | Samples per training step |

---

## 6. How to Run

```bash
# 1. Clone the repository
git clone https://github.com/saranya149/char-transformer-llm.git
cd char-transformer-llm

# 2. Install requirements
pip install -r requirements.txt

# 3. Put your dataset in the same folder as text.txt

# 4. Run
python loaddata.py
```

**Output:** dataset info, model summary, training loss per epoch, the saved model file, and the generated text.

---

## 7. Requirements

```
tensorflow
numpy
```

---

## 8. Limitations

- Only one Transformer block, so output is simple and not like real GPT quality.
- Works at character level, so it learns spelling patterns before meaning.
- Better results need a bigger `text.txt` and more epochs.

---

## 9. Author

**Saranya T** - [GitHub: saranya149](https://github.com/saranya149)
