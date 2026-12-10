#!/bin/bash
#SBATCH --output=/users/dancha/jobs/iceberg.%j
#SBATCH --error=/users/dancha/jobs/erroriceberg.%j.%N.err
#SBATCH --job-name=iceberg
#SBATCH --nodes=1
#SBATCH --ntasks=22
#SBATCH --cpus-per-task=1
#SBATCH --mem=150G
#SBATCH --time=128:30:00
#SBATCH --partition=rocky
#SBATCH --account=rocky
#SBATCH --mail-type=begin,end,fail,requeue
#SBATCH --mail-user=dancha@bas.ac.uk



. /users/dancha/spack/share/spack/setup-env.sh
spack env activate fenicsx
cd /users/dancha/Icebergpaperfigures


# mpirun --bind-to none -n $SLURM_NTASKS python3 scripts/iceberg.py --lstar 0.02 --dt 0.25 --height 600 --nondim_length 2 --type ssa --cellfactor 2 --cracks 0 --nt 2 --strength_deg 0 --save_bp True
# mpirun --bind-to none -n $SLURM_NTASKS python3 scripts/iceberg.py --lstar  0.005 --dt 2.5 --height 510 --nondim_length 10 --type icebergsymm --cellfactor 1.0 --strength_deg 0 --Ttop -5 --Tbot -5 --nt 1500 --relax_time 400 --lfactor 2
mpirun --bind-to none -n $SLURM_NTASKS python3 scripts/iceshelf.py --l 2.5 --dtstar 2.0 --height 400 --strength 141.4 --nt 100000
# mpirun --bind-to none -n $SLURM_NTASKS python3 scripts/iceshelfmultirate.py --l 2.5 --dtstar 2.0 --height 550 --suffix fast3
# mpirun --bind-to none -n $SLURM_NTASKS python3 scripts/iceshelf_every_n.py --l 5 --dtstar_no_damage 2.0 --dtstar_damage 2.0 --damage_every 100 --height 550 --nondim_length 10 --cellfactor 1 --strength 100 --min_its 10 --max_its 350
# mpirun --bind-to none -n $SLURM_NTASKS python3 scripts/degradationtest.py --lstar  0.001 --cellfactor 2.0
# mpirun --bind-to none -n $SLURM_NTASKS python3 scripts/ssa.py --lstar  0.01 --cellfactor 2.0 --height 600 --save_bp True