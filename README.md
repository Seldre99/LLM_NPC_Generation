# 👤 Recast, Not Rewritten: How Language Adaptation Reshapes Social Roles and Personality Attributions in Large Language Models
This repository contains the code used to analyze the outputs of a large-scale NPC generation experiment designed to study how Large Language Models represent people through social-role assignment and personality attribution.
The study compares base and language-adapted LLMs from the Llama, Qwen, and Gemma families in a controlled character-generation setting. Models are prompted with combinations of demographic attributes, including gender, ethnicity, and body type, across different game genres and prompting perspectives.
The generated characters are analyzed in terms of:
* assigned social roles;
* OCEAN personality traits;
* demographic–role associations;
* role diversity and distribution;
* differences between base and language-adapted models;
* effects of generation conditions such as perspective, game setting, temperature, and prompt language.

## 📌 Motivation
Language-adapted LLMs are commonly evaluated in terms of linguistic performance, while considerably less attention is paid to how adaptation may affect the way models represent people.
Continual Pre-Training procedure can modify the cultural knowledge, values, and associations encoded by a model. As a result, an adapted model may assign different social roles or personality characteristics to individuals even when the demographic information provided in the prompt remains unchanged.
This project investigates whether such representational changes are consistent across model families and adaptation approaches, and whether changes in social-role assignment are accompanied by corresponding changes in personality attribution.
Video-game NPC generation provides a controlled setting for this analysis because demographic characteristics can be explicitly specified while allowing the model to independently generate a character's role and personality.

## 📖 Repository Structure
The analysis scripts should be executed in the following order:
* `csv_analysis.py` - Performs the initial analysis of the CSV files containing the generated characters and their assigned roles. It processes the model outputs and prepares the role-related information required by the subsequent analyses.
* `ocean_analysis.py` - Analyzes the OCEAN personality traits extracted from the model output files.
* `single_role_analysis.py` - Creates contingency tables comparing base models and their corresponding language-adapted variants.
* `singole_role_base_analysis.py` - Creates contingency tables considering base models only.
* `role_distribution_analysis.py` - Computes and analyzes the overall distribution of generated social roles.
* `total_ocean_distribution.py` - Computes and analyzes the overall distributions of the OCEAN personality traits.
* `cramer_analysis.py` - Performs analyses based on Cramér's V to quantify the strength of associations between demographic variables and assigned social roles.
* `statistic_analysis_1.py` - Performs the main statistical analyses across the complete set of models.
* `statistic_analysis_2.py` - Performs a more detailed analysis at the individual-model level. The script generates summary files containing the main statistics and results for each analyzed model.

## 🚀 Reproducibility Guide
### Requirements
Recommended Python 3.10+
```
pip install -r requirements.txt
```
### Configure the analysis
Before executing each analysis script, specify the model and the directory containing the corresponding experimental outputs.
Each analysis is associated with one of the two prompting perspectives used in the experiments:
* npc: NPC perspective;
* narrative: Narrative Designer perspective.
Therefore, the appropriate model and perspective directory must be configured in each script before execution.
For example, the input directory should point to the folder containing the generations associated with the selected model and perspective.

### Run the analysis
The scripts should be executed in the same order used in the repository structure.

## Purpose
The purpose of this repository is to provide the analysis pipeline used to evaluate the generated NPC dataset and support the reproducibility of the experiments presented in the associated paper.

