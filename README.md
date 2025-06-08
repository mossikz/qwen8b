---
library_name: transformers
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3-14B-Base/blob/main/LICENSE
pipeline_tag: text-generation
base_model:
- Qwen/Qwen3-14B-Base
---
# 🏥 Qwen3-14B for Medical PHI De-identification

> ⚡ **Qwen3-14B** is a powerful causal language model adapted for **clinical text de-identification**, fine-tuned to identify and extract PHI (Protected Health Information) using structured prompts and output.  
> 🏆 This model was part of the winning solution for the [Codabench PHI De-identification Challenge](https://www.codabench.org/competitions/4890/?secret_key=38d92718-cc4d-4907-9c65-c73419671268#/pages-tab).

---

## 🔍 Task Objective

This model is designed to **identify PHI entities** from unstructured medical texts and output them in a strict Codabench-compatible format.

It supports the following PHI categories:

| Category Group   | PHI Labels                                                                                                                                      |
|------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| **Name**         | `PATIENT`, `DOCTOR`, `FAMILYNAME`, `PERSONALNAME`                                                                                               |
| **Occupation**   | `PROFESSION`                                                                                                                                     |
| **Location**     | `ROOM`, `DEPARTMENT`, `HOSPITAL`, `ORGANIZATION`, `STREET`, `CITY`, `DISTRICT`, `COUNTY`, `STATE`, `COUNTRY`, `ZIP`, `LOCATION-OTHER`            |
| **Date/Time**    | `DATE`, `TIME`, `DURATION`, `SET`                                                                                                               |
| **Contact Info** | `PHONE`, `URL`                                                                                              |
| **Identifiers**  | `MEDICAL_RECORD_NUMBER`, `ID_NUMBER` |
| **Age**          | `AGE`                                                                                                                                            |
| **Other**        | `OTHER`                                                                                                                                          |

---

## 📥 Input Format (Prompt)

You must follow **this structured prompt format**:

```text
### PROMPT
You are a medical de-identification model. Your task is to extract protected health information (PHI) from clinical text and categorize them based on the following list.

You must output in the following format:
1. Read the ### INPUT.  
2. Identify the following PHI categories: PATIENT、DATE、DOCTOR、DURATION、CITY、FAMILYNAME、TIME、PERSONALNAME、COUNTRY、AGE、HOSPITAL、STATE、LOCATION-OTHER、SET、DEPARTMENT、PROFESSION、URL、ORGANIZATION、PHONE、STREET、DISTRICT、COUNTY、ID_NUMBER、MEDICAL_RECORD_NUMBER、ZIP  
3. For each category, search the text for matches:  
   - If found, output `PHI|WORDS` (WORDS taken exactly from ### INPUT), with multiple entries separated by "、".  
   - If none found at all, return only one line: `PHI|NULL`.  
4. In the ### OUTPUT block, list only the matched categories. Do not include unmatched ones.

### INPUT
{input_text}

### OUTPUT
```

---

## 🧠 Inference Example

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen3-14B-Base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype="auto"
)

def create_phi_prompt(input_text):
    """Create the structured prompt for PHI de-identification"""
    return f"""### PROMPT
You are a medical de-identification model. Your task is to extract protected health information (PHI) from clinical text and categorize them based on the following list.

You must output in the following format:
1. Read the ### INPUT.  
2. Identify the following PHI categories: PATIENT、DATE、DOCTOR、DURATION、CITY、FAMILYNAME、TIME、PERSONALNAME、COUNTRY、AGE、HOSPITAL、STATE、LOCATION-OTHER、SET、DEPARTMENT、PROFESSION、URL、ORGANIZATION、PHONE、STREET、DISTRICT、COUNTY、ID_NUMBER、MEDICAL_RECORD_NUMBER、ZIP  
3. For each category, search the text for matches:  
   - If found, output `PHI|WORDS` (WORDS taken exactly from ### INPUT), with multiple entries separated by "、".  
   - If none found at all, return only one line: `PHI|NULL`.  
4. In the ### OUTPUT block, list only the matched categories. Do not include unmatched ones.

### INPUT
{input_text}

### OUTPUT
"""

def extract_phi(text):
    """Extract PHI from medical text"""
    prompt = create_phi_prompt(text)
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the output section
    output_section = result.split("### OUTPUT")[-1].strip()
    return output_section

# Sample usage
sample_text = "The surgery was performed by Dr. Amanda Reyes on August 15, 2030, at Riverside Medical Center in Ohio."

result = extract_phi(sample_text)
print("Extracted PHI:")
print(result)
```

### Expected Output:
```
DOCTOR|Dr. Amanda Reyes、DATE|August 15, 2030、HOSPITAL|Riverside Medical Center、STATE|Ohio
```

---

## 📋 Usage Tips

1. **Input Format**: Always use the exact prompt structure with `### PROMPT`, `### INPUT`, and `### OUTPUT` sections
2. **Output Parsing**: The model outputs PHI in the format `CATEGORY|EXTRACTED_TEXT`
3. **Multiple Entities**: Multiple entities of the same category are separated by "、"
4. **No Matches**: If no PHI is found for a category, it won't appear in the output
5. **Exact Extraction**: The model extracts text exactly as it appears in the input

---

## ⚙️ Model Configuration

- **Base Model**: Qwen3-14B-Base
- **Fine-tuning**: Specialized for medical PHI de-identification
- **Output Format**: Codabench-compatible structured format
- **Language Support**: Primarily English medical texts

---

## 🎯 Performance

This model was part of the winning solution in the Codabench PHI De-identification Challenge, demonstrating high accuracy in:
- Medical entity recognition
- PHI category classification
- Structured output generation

---

## 📜 License

This model is released under the Apache 2.0 License. See the [LICENSE](https://huggingface.co/Qwen/Qwen3-14B-Base/blob/main/LICENSE) file for details.

---

## 🤝 Citation

If you use this model in your research, please cite:

```bibtex
@misc{qwen3-14b-medical-phi,
  title={Qwen3-14B for Medical PHI De-identification},
  author={AUSTIN2526},
  year={2024},
  howpublished={\url{https://huggingface.co/[your-username]/qwen3-14b-medical-phi}}
}
```