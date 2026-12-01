# Details
This project has the goal of solubilizing proteins through iterative mutation, guided by protein language models.

## Theory
Deep learning and protein language models are able to capture the language of protein sequences, as well as the rules of sequence-structure relationships. For these models, training sets of protein sequence data (essentially multiple sequence alignments) may intentionally reflect certain underlying protein properties. For instance a model trained on only soluble proteins can predict/infer about which protein sequences fold into soluble proteins. We are interested in these types of models for this project.

Multiobjective optimization algorithms can use sequence-based models to score mutant protein sequences and allow for iterative, solubility-focused optimization of input protein sequence(s).

## Notes
All sequence data is kept local and not sent to servers. 
Model weights are kept locally. 
Main script designed to work on the Della computing cluster, ideally with GPU acceleration. 
https://researchcomputing.princeton.edu/systems/della#GPU-Jobs

# Methodology 

## Key Objectives and Scorers
1. Solubility scoring: DeepSolNet enables scoring of mutant protein structures. It is fast with GPU acceleration and should be able to run entirely locally using its model.
2. Structure-conditioned log-likelihood: ESM3 enables scoring of protein sequences conditioned over several different unmasked tracks, including sequence, structure, and function, among others. We are interested in the structure track, as this conditions the iterative mutation process using the original coordinates of the input protein file. The metric should be structure-conditional Negative Log-Likelihood, or something similar. 
3. Change in folding stability (delta-delta-G) between a mutant sequence and host sequence. JanusDDG can score this well, as it is physics-based, operates on sequences, and scores DDG for mutant sequences with even large numbers of mutations. 


## Optimization Algorithm
2. NSGA-II or NSGA-III via pymoo. 
Non-dominated genetic sorting algorithms are good at handling multiple objectives by generating Pareto fronts of the solution space, and ensuring the objective-based optimization doesn't get caught in local minima too often, which is essential for navigating the landscape of protein sequences. Termination occurs once an arbitrary input number of rounds of optimization have occurred. 


## Implementation 
The script of solubilize.py takes several required inputs: path to a protein sequence (.faa, .fasta, other fasta endings) or string of the identifier and sequence, path to a protein structure file (pdb or cif), a list of fixed residues to not mutate, and an integer N that is the number of rounds of optimization that occur. The optimization algorithm in solubilize.py reads the fasta file and processes it into an identifier and sequence format, and it builds the list of residue indices that can be mutated. Applies crossover operator from NSGA-II to swap the mutations of different individuals (sequences) in the population, and for this we use default NSGA-II tournament-style selection of parents and child generation mechanics, as long as children don't replace parents. Crossover doesn't choose a point to split the parents that interferes with a fixed region of the sequence, or if it does it restores the fixed region's original sequence from the input.

Following crossover, mutation is applied. For each sequence in the new population (size=1 at the start) which includes both parents and children, an index to mutate is randomly selected, and the 19 other mutant sequences with a different choice of amino acid at that position are created and added to the population only if they are unique (in that the population does not currently have that sequence). Each sequence in the now mutated and crossed population are scored by the three scorers: DeepSolNet, ESM3, JanusDDG. The scoring functions output values that can be processed by NSGA-II (so ideally the values get smaller or minimized in some way). 
- DeepSolNet outputs a probability between 0 and 1, where 1 is more soluble and 0 is less soluble. This is negated so that NSGA-II can minimize it.
- JanusDDG outputs floats that can be negative for destabilizing or higher positive values for stabilizing, not necessarily bounded by 1 and -1. Is negated for NSGA-II minimization.
- ESM3 outputs positive values that approach 0 as predicted likelihood increases. This is great already.

A Pareto front is generated for all the sequences (parents and children) based on their scores. Population cap of 150 sequences. All sequences are kept if the size remains <= 150, but if population exceeds 150, only the top 100 best according to the Pareto Fronts + 50 randomly chosen non-best (not in the 100) survive and move to the next round, while the rest are discarded/don't survive.

The following rounds repeat this process. Throughout the iterative process sequences are given IDs using mutation convention, e.g. A76L for alanine changing to leucine at 76. So "original_protein_ID-A76L-L90A" could be a mutant with two deviations from the input sequence. And so on. 
If sequences emerge that have already been scored (i.e. in a previous round they were discarded) reduce computation by reusing their previously computed score, which can be found in a dictionary cache of all sequence IDs and their scores. This cache can be formatted into a csv file: original_protein_ID-history.csv.
Per normal NSGA-II standards, we don't decrease the population size. We terminate after N rounds of guided mutation, where N came from the script input. 
The final outputs of solubilize.py are a sol_original_protein_ID.fasta file and sol_original_protein_ID.csv file. The fasta file is a simple list of the surviving 150 sequences, in order of Pareto front and then fewest mutation count, and then alphanumerical order of identifiers if tiebreaks are needed. The csv file records from left to right: seq ID, pareto front #, and amino acid sequence, for all 150 surviving sequences. Same order as the fasta file. 

Solubilize.py is modularized into different parts, like parsing step, crossover step, mutation step, scoring step, writing step, and whatever other sections are needed. The scoring step relies on three scoring functions which can utilize gpu acceleration, or optionally not use gpu acceleration if solubilize.py is given the flag --cpu-only.

We note that ESM3 has many different tracks but the SASA track remains masked as to allow for greater variability in solutions. SS track stays unmasked. 

We also note that Janus-DDG takes CSV inputs with specific formatting, so create an  intermediate dir called immdir to hold this and other intermediate files (like the DDG scores of discarded mutants). 

Optional arguments:
--outdir=where to write sol_original_protein_ID.csv
--immdir=directory for immediate files, also is the place to write JanusDDG intermediate csv files and the history csv file. 
Defaults for outdir and immdir is the working directory from where the script is run (not the same directory as the script necessarily). 
--job_name=name of the job, if used this gets prepended to output fasta and csv file, as well as to "outdir" and "immdir"

## Project filetree

The main solubilize.py file contains logic for parsing input data, executing crossover and random mutation on the solutions through NSGA-II, etc. 
The reference-files currently has some reference code for the way ESM3 protein objects are set up, how ESM3 methods and functions are used together in a way that enables scoring of sequences. These are only examples and not sure if they work... 

/inputs are for users to utilize when specifying paths to sequence and structure files. Same for /outputs.

/models contains any downloaded weights or code needed to run the scoring functions. 
