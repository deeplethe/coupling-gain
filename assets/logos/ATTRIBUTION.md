# Vendor marks used in Figure 5

The seven SVG files in this directory identify the model families plotted in the panel figure.
They are single-path monochrome glyphs taken from [Simple Icons](https://simpleicons.org)
(`simple-icons` npm package). The icon *path data* in that project is released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The marks themselves remain trademarks of their respective owners. They are reproduced here
solely to identify the commercial models that were measured, which is nominative use: the paper
neither claims affiliation with, nor endorsement by, any of these vendors.

| file | family in the figure | mark |
|---|---|---|
| `llama.svg` | Llama | Meta |
| `openai.svg` | GPT | OpenAI |
| `qwen.svg` | Qwen | Qwen / Alibaba |
| `google.svg` | Gemini / Gemma | Google Gemini |
| `mistral.svg` | Mistral | Mistral AI |
| `anthropic.svg` | Claude | Anthropic |
| `deepseek.svg` | DeepSeek | DeepSeek |

The five remaining families in the panel (Amazon, Microsoft, Cohere, Perplexity, xAI, together
seven models) are pooled into one neutral category and carry no mark.

`make_figures.py` renders these by converting each `d` attribute to a matplotlib path, so the
figure stays fully vector and introduces no raster image and no Type 3 font.
