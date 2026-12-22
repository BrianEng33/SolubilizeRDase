import random
import argparse

# Taking in arguments for WT sequence, # new sequences, fixed residues, and min seq similarity threshold
parser = argparse.ArgumentParser(description="Process input sequence or fasta file with one sequence, a list of fixed residues, and a float for minimum sequence similarity of randomized sequences")
parser.add_argument("--id", type=str, required=True, help="Protein sequence name.")
parser.add_argument("--sequence", type=str, required=True, help="Protein sequence to be randomly mutated.")
parser.add_argument("--count", type=int, required=True, help="Number of randomly mutated protein sequences.")
parser.add_argument("--min-similarity", type=float, default=0.3, required=True, help="Minimum sequence similarity that a sequence can possibly have with the original. This is standard Seq ID used in MSAs.")
parser.add_argument("--fixed-residues", help="List of residue indices that don't change. Format: \"1, 2, 50\"")

args = parser.parse_args() # get the arguments

# argument validation
if (len(args.id) == 0): raise SystemExit("--id must be a string of some length.") 
id = args.id
if args.count < 1:
  raise SystemExit("--count must be at least 1.") 
m = args.count
if ((args.min_similarity < 0) or (args.min_similarity > 1)): 
  raise SystemExit("Invalid minimum sequence similarity provided.")
minsim = args.min_similarity
fixed_res = str(args.fixed_residues).split(", ") # string -> python list separated by ", "
#fixed_list = fixed_res.split(", ") 
# note: fixed_res is not implemented yet

sequence = args.sequence # sequence in string format 
n = len(sequence) 

alphabet = set(['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y'])
expanded = set(['B', 'J', 'O', 'U', 'X', 'Z'])
for res in sequence: 
  if res in expanded: alphabet.add(res.upper()) # adapt to expanded amino acid characters

max_changes = int((1 - minsim) * n) # get the max # possible amino acid substitutions 

# open new fasta file in same directory:
filename = "variants-" + id + "-min" + str(minsim) + "seqid.fasta"
with open(filename, "w", encoding="utf-8") as file:
  file.write(">" + id + "\n") # write the header
  file.write(sequence + "\n") # write the first sequence
  #file.write("Hello, world!\n") 

  for i in range(m): # for as many new sequences as we have to generate
    # random seqid determination
    num_changes = random.randint(0, max_changes) # number of changes for the ith sequence
    indices = random.sample(range(n), num_changes) # excludes n, but this is good for indices

    #print(num_changes) 
    #print(indices)

    new_sequence = sequence
    mut_record = "" # for storing a record of the mutations 
    
    for pos in indices: # iterate over the positions to be changed
      original = sequence[pos] # save original residue
      choices = alphabet.copy() 
      choices.remove(original.upper()) # remove the amino acid from the list of choices to mutate
      choices = tuple(choices) # convert to tuple because random.choice does not work with sets, which are unordered
      c = random.choice(choices) # choose random different amino acid at this position
      new_sequence = new_sequence[:pos] + str(c) + new_sequence[pos+1:]
      #new_sequence[pos] = c # assignment
      # save record of the mutation: -O53N for Old amino acid, New amino acid
      mut_record = mut_record + "-" + original.upper() + str(pos) + c
      
    # write the new sequence as a fasta entry 
    file.write(">" + id + mut_record + "\n") # write header of new sequence
    file.write(new_sequence + "\n")

# file closes.





  
  
  
    











