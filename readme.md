# Bi-GPT  

Bi-GPT is an anonymous codebase that provides implementations for:  

- **Pre-training** (based on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory))  
- **Fine-tuning for text generation tasks** (based on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory))  
- **Named Entity Recognition (NER)**  
- **Multiple Choice Question (MCQ) tasks**  

This repository is designed for research and experimentation with both pre-training and downstream fine-tuning tasks.  

---

## Features  

- **Pre-training**: Train bidirectional large language models from base LLMs.  
- **Generation Fine-tuning**: Adapt models for QA tasks.  
- **NER**: Labeling for entity recognition.
- **MCQs**: Support for multiple-choice question tasks.  

---

## Installation  

```bash
cd Bi-GPT
conda env create -f env.yml