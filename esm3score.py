# references:
# https://colab.research.google.com/github/biohub/esm/blob/main/cookbook/tutorials/esmprotein.ipynb#scrollTo=FYDalN5d1ZUi 
# https://biopython.org/docs/1.84/Tutorial/chapter_pdb.html 

# standard Python imports
import sys # for exit status
import argparse # argparse standard
import io # for cif -> pdb
import os # for telling ESM3 where to look for the model
from pathlib import Path # dynamic filepath generation relative to repo

# imports needed for GPU-compatibility (if needed)

# Keep model access offline; the ESM3 weights are loaded from MODEL_ROOT below.
os.environ["HF_HUB_OFFLINE"] = "1"
# Resolve the repo root relative to this script's location
# .parent = src/, .parents[1] = my-repo/

# imports needed for ESM3 
import torch # as ESM3 is built on it, helpful to have it
from esm.models.esm3 import ESM3 # important for accessing the local model
# ESMProteins should interact with ESM3InferenceClient
from esm.sdk.api import ESMProtein, ESM3InferenceClient 
from esm.utils.structure.protein_chain import ProteinChain
from esm.utils.types import FunctionAnnotation # not sure if needed yet

# BioPython modules - usage commented beneath.
from Bio import SeqIO # for parsing fasta files
from Bio.PDB import PDBIO, PDBParser, Select # Bio.PDB has methods for parsing structural files
#parser = PDBParser(PERMISSIVE=1)
#structure_id = "1fat" 
#filename = "pdb1fat.ent"
#structure = parser.get_structure(structure_id, filename) # accepts filepath for filename

from Bio.PDB.MMCIFParser import MMCIFParser
#parser = MMCIFParser()
#structure = parser.get_structure("1fat", "1fat.cif")

#from Bio.PDB.binary_cif import BinaryCIFParser
#parser = BinaryCIFParser()

# Dynamic identification of filepath of esm3 model. 
# suggested by GPT I think
PROJECT_ROOT = Path(__file__).resolve().parent # one level up from the script
MODEL_ROOT = PROJECT_ROOT / "models"


def load_local_esm3(device): # GPT-suggested solution for loading local model
    """Load ESM3 and its structure encoder from the repository's local model folder.

    The ESM library normally resolves these weights through the Hugging Face
    snapshot cache. Redirect its lookups temporarily so this load stays local.
    """
    model_root = MODEL_ROOT / "esm3-sm-open-v1"
    # These are the only checkpoint files needed for structure-conditioned scoring.
    required_files = (
        "data/weights/esm3_sm_open_v1.pth",
        "data/weights/esm3_structure_encoder_v0.pth",
    )
    missing_files = [name for name in required_files if not (model_root / name).is_file()]
    if missing_files:
        missing = ", ".join(str(model_root / name) for name in missing_files)
        raise FileNotFoundError(f"Missing local ESM3 model files: {missing}")

    import esm.pretrained as esm_pretrained
    import esm.utils.constants.esm3 as esm3_constants

    original_pretrained_data_root = esm_pretrained.data_root
    original_constants_data_root = esm3_constants.data_root
    # ESM calls each lookup with a model name; return our local repository root.
    esm_pretrained.data_root = lambda _model: model_root
    esm3_constants.data_root = lambda _model: model_root
    try:
        model = ESM3.from_pretrained("esm3_sm_open_v1", device=device)
        if device.type == "cpu":
            # The CPU structure features are float32; match the checkpoint to avoid dtype errors.
            model = model.float()
        # ESM loads this encoder lazily when coordinates are first encoded.
        model.get_structure_encoder()
    finally:
        # Do not leave process-wide ESM loader state modified after initialization.
        esm_pretrained.data_root = original_pretrained_data_root
        esm3_constants.data_root = original_constants_data_root
    return model.eval()

# checks structural file and will get ID from fasta file and type from arg parsing  
def parse_structure_file(ID, filepath, type): 
    match type: # an improvement would be using try, except
        case "pdb":
            structure_parse = PDBParser(PERMISSIVE=1)
            structure = structure_parse.get_structure(ID, filepath)
        case "cif": 
            structure_parse = MMCIFParser()
            structure = structure_parse.get_structure(ID, filepath)
        #case "bcif":
            #structure_parse = BinaryCIFParser()
            #structure = structure_parse.get_structure(ID, filepath)
        
    # get the first model
    model = structure[0]
    s = []
    residues = model.get_residues() # residues gets all residues from all chains in the model.
    # check to see if there are nontrivial residues in the chain
    for res in residues:
        s.append(res.get_resname()) # add residue names to the residue list. 
        # there was prob an easier way to do this...
    if len(s) <= 1: 
        sys.exit("Not a valid structural file. Resisdue count must be 2 or greater.")

    # create ProteinChain and ESMProtein objects, which will be necessary. 
    if type=="pdb":
        protein_chain = ProteinChain.from_pdb(filepath, chain_id="A", id=ID)
        # from_pdb accepts local file path for the structural file.
    if type=="cif":
        # cannot use from_cif as it doesn't exist.     
        # Parse the mmCIF file by converting to PDB file.
        #Write chain A to "an in-memory PDB stream" (AIO)
        pdb_io = PDBIO() # BioPDB class for writing Structure object or Structure subset to PDB or PQR file. - AIO
        pdb_io.set_structure(structure) # set a new pdb object to the structure variable

        pdb_stream = io.StringIO() # we imported io for this 
        # could have also called this a pdb_buffer = io.StringIO()
        pdb_io.save(pdb_stream) # AIO wanted us to def a selector ChainSelect class. We don't
        # instead .save method writes a PDB file to the filepath of pdb_stream
        # but because pdb_stream is an io.StringIO() text steram, it just exists in mem, no new file created locally
        # which is perfect
        print(".cif converted to .pdb file in memory.") # Confirmation
        pdb_stream.seek(0) # move file cursor to byte pos 0. 

        protein_chain = ProteinChain.from_pdb(pdb_stream, chain_id="A", id=ID)

    # Create ESMProtein object
    protein = ESMProtein.from_protein_chain(protein_chain)
    
    return protein, protein_chain

# processing arguments: input pdb or cif file, fasta file

# """esm3score.py --protein_path=/path/to/pdb/or/cif --seq_path=/path/to/fasta/file 
#            optional: --output_path=/path/to/write/results """


# Define our ArgumentParser object named parser - standard.
parser = argparse.ArgumentParser( 
    description="Use ESM3 logits to score protein sequence mutants, conditioned on original protein sequence and structure.")
# Defining "--pdb_path" automatically supports BOTH:
#   --pdb_path /path/to/file.json
#   --pdb_path=/path/to/file.json
parser.add_argument("--protein_path", type=str, required=True, help="Path to PDB or CIF input file.")
parser.add_argument("--seq_path", type=str, required=True, help="Path to .fasta file of sequences.")
# optional arguments
parser.add_argument("--output_path", type=str, help="Directory to write results to.")

# extract command line arguments
args = parser.parse_args() 
print(f"Protein structural file: {args.protein_path}")
print(f"Sequence file: {args.seq_path}")
print(f"Output directory: {args.protein_path}")

# defining variables
protein_path = args.protein_path
seq_path = args.seq_path
# outdir = args.output_path

# processing fasta file of original sequence and mutant sequence(s)
IDs = []
sequences = []
#i = 0
# extract all sequences from fasta using SeqIO.parse()
# should still be able to read fasta-formatted files without .fasta or .fa extension
for record in SeqIO.parse(seq_path, "fasta"): # suggested by AIO
    IDs.append(record.id)          # Identifier (first word after '>')
    sequences.append(str(record.seq))  # list of sequences 
    #i = i + 1
    print(record.id, record.seq)
if len(sequences) < 2: # check to make sure there's mutants in the fasta file.
    sys.exit("Stopping script due to no mutants or no sequence.")

# check the structural file type: 
type = ""
if "pdb" in protein_path.lower()[-3:]:
    type = "pdb"
elif "cif" in protein_path.lower()[-3:]:
    type = "cif"

# parse_structure_file() checks that the structural file has nontrivial protein chain
protein, protein_chain = parse_structure_file(IDs[0], protein_path, type) 
# returns ESM3Protein and ProteinChain object

# Print test that worked, for version pushed to git commit.  
print("Protein is:")
print(protein) # outputs all parts of the protein
print(protein.sequence) # outputs the sequence
print(protein.secondary_structure) # outputs None
print(protein.sasa) # outputs None
print(protein.function_annotations) # outputs None
print(protein.coordinates) # outputs a tensor of coordinates

# setting up the ESM3 model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_local_esm3(device)

print("Printing model:")
print(model) # to test
#tokenizer = EsmSequenceTokenizer()



#print("Protein Chain is:")
#print(protein_chain)

# some tutorials set secondary structure: protein.secondary_structure = get_approximate_ss(protein_chain)
# but we skip this so that it remains masked and doesn't affect the scoring too much (we want diverse sequences)
# Combining both 3D coordinates w/ SS (SS8) for same residues can be redundant and over-constraining for scoring - AIO

# former ESM3 object creation:
#str_io = rcsb.fetch(pdb_id, "pdb")
#protein_chain = ProteinChain.from_pdb(str_io, chain_id=chain_id, id=pdb_id)
#protein = ESMProtein.from_protein_chain(protein_chain)
#protein_chain = ProteinChain.from_pdb(structure, chain_id="A", id=name)
# from_pdb accepts a local file path for the structural file.
#protein = ESMProtein.from_protein_chain(protein_chain)

# best way to go about scoring may be to use this reference, but it's for esmc:
# https://github.com/Biohub/esm/blob/main/cookbook/tutorials/esmc_mutation_scoring.ipynb 
# reliance on: get_leave_one_out_logits() which is custom defined to process a client and sequence 
# and return probabitilies of mutations happening at each position in the sequence. 



# involves definition of sequence and structure tracks

# creation 

# scoring function 