import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="")

    parser.add_argument('--root_dir', type=str, default='../datasets')
    parser.add_argument('--dataset', type=str, default='reverie', choices=['reverie'])
    parser.add_argument('--output_dir', type=str, default='default', help='experiment id')
    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--tokenizer', choices=['bert', 'xlm'], default='bert')

    parser.add_argument('--fusion', choices=['global', 'local', 'avg', 'dynamic'])
    parser.add_argument('--dagger_sample', choices=['sample', 'expl_sample', 'argmax'])
    parser.add_argument('--expl_max_ratio', type=float, default=0.6)
    parser.add_argument('--loss_nav_3', action='store_true', default=False)

    # Auxiliary world models.  The legacy CVAE and destination-room SPM use
    # different state encoders/checkpoints and therefore cannot run together.
    world_model_group = parser.add_mutually_exclusive_group()
    world_model_group.add_argument(
        '--use_world_model', action='store_true', default=False
    )
    world_model_group.add_argument(
        '--use_spm_dest_room', action='store_true', default=False
    )
    parser.add_argument('--vae_ckpt_file', type=str, default=None)
    parser.add_argument('--dest_room_type_file', type=str, default=None)
    parser.add_argument('--room_type_feat_file', type=str, default=None)
    parser.add_argument('--room_type_feat_size', type=int, default=2048)
    parser.add_argument(
        '--pred_horizon', type=int, default=3,
        help='number of future 768-dimensional states to predict'
    )
    parser.add_argument(
        '--multistep_loss_gamma', type=float, default=0.8,
        help='discount factor for multi-step state prediction loss'
    )
    parser.add_argument(
        '--world_model_beta', type=float, default=3.0,
        help='KL weight for the CVAE world model'
    )
    parser.add_argument('--pre_action_loss_weight', type=float, default=1.0)

    # distributional training (single-node, multiple-gpus)
    parser.add_argument('--world_size', type=int, default=1, help='number of gpus')
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument("--node_rank", type=int, default=0, help="Id of the node")
    
    # General
    parser.add_argument('--iters', type=int, default=100000, help='training iterations')
    parser.add_argument('--log_every', type=int, default=1000)
    parser.add_argument('--eval_first', action='store_true', default=False)

    # Data preparation
    parser.add_argument('--max_instr_len', type=int, default=80)
    parser.add_argument('--max_action_len', type=int, default=15)
    parser.add_argument('--max_objects', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--ignoreid', type=int, default=-100, help='ignoreid for action')
    
    # Load the model from
    parser.add_argument("--resume_file", default=None, help='path of the trained model')
    parser.add_argument("--resume_optimizer", action="store_true", default=False)

    # Augmented Paths from
    parser.add_argument("--multi_endpoints", default=False, action="store_true")
    parser.add_argument("--multi_startpoints", default=False, action="store_true")
    parser.add_argument("--aug_only", default=False, action="store_true")
    parser.add_argument("--aug", default=None)
    parser.add_argument('--bert_ckpt_file', default=None, help='init vlnbert')

    # Listener Model Config
    parser.add_argument("--ml_weight", type=float, default=0.20)
    parser.add_argument('--entropy_loss_weight', type=float, default=0.01)

    parser.add_argument("--features", type=str, default='vitbase')
    parser.add_argument('--obj_features', type=str, default='vitbase')

    parser.add_argument('--fix_lang_embedding', action='store_true', default=False)
    parser.add_argument('--fix_pano_embedding', action='store_true', default=False)
    parser.add_argument('--fix_local_branch', action='store_true', default=False)

    parser.add_argument('--num_l_layers', type=int, default=9)
    parser.add_argument('--num_pano_layers', type=int, default=2)
    parser.add_argument('--num_x_layers', type=int, default=4)

    parser.add_argument('--enc_full_graph', default=False, action='store_true')
    parser.add_argument('--graph_sprels', action='store_true', default=False)

    # Dropout Param
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--feat_dropout', type=float, default=0.3)

    # Submision configuration
    parser.add_argument('--test', action='store_true', default=False)
    parser.add_argument("--submit", action='store_true', default=False)
    parser.add_argument('--no_backtrack', action='store_true', default=False)
    parser.add_argument('--detailed_output', action='store_true', default=False)

    # Training Configurations
    parser.add_argument(
        '--optim', type=str, default='rms',
        choices=['rms', 'adam', 'adamW', 'sgd']
    )    # rms, adam
    parser.add_argument('--lr', type=float, default=0.00001, help="the learning rate")
    parser.add_argument('--decay', dest='weight_decay', type=float, default=0.)
    parser.add_argument(
        '--feedback', type=str, default='sample',
        help='How to choose next position, one of ``teacher``, ``sample`` and ``argmax``'
    )
    parser.add_argument('--epsilon', type=float, default=0.1, help='')

    # Model hyper params:
    parser.add_argument("--angle_feat_size", type=int, default=4)
    parser.add_argument('--image_feat_size', type=int, default=2048)
    parser.add_argument('--obj_feat_size', type=int, default=2048)
    parser.add_argument('--views', type=int, default=36)

    # # A2C
    parser.add_argument("--gamma", default=0.9, type=float, help='reward discount factor')
    parser.add_argument(
        "--normalize", dest="normalize_loss", default="total", 
        type=str, help='batch or total'
    )
    parser.add_argument('--train_alg', 
        choices=['imitation', 'dagger'], 
        default='imitation'
    )

    args, _ = parser.parse_known_args()

    if args.pred_horizon < 1:
        parser.error('--pred_horizon must be >= 1')
    if not 0.0 <= args.multistep_loss_gamma <= 1.0:
        parser.error('--multistep_loss_gamma must be in [0, 1]')
    if args.world_model_beta < 0:
        parser.error('--world_model_beta must be >= 0')
    if args.pre_action_loss_weight < 0:
        parser.error('--pre_action_loss_weight must be >= 0')
    if args.room_type_feat_size < 1:
        parser.error('--room_type_feat_size must be >= 1')
    if args.use_world_model and not args.vae_ckpt_file:
        parser.error('--vae_ckpt_file is required with --use_world_model')
    if args.use_world_model and (
        args.image_feat_size != 768 or args.obj_feat_size != 768
    ):
        parser.error(
            '--use_world_model currently requires --image_feat_size 768 '
            'and --obj_feat_size 768'
        )
    if args.use_spm_dest_room and args.image_feat_size != 768:
        parser.error(
            '--use_spm_dest_room currently requires --image_feat_size 768'
        )

    args = postprocess_args(args)

    return args


def postprocess_args(args):
    ROOTDIR = args.root_dir

    # Both REVERIE auxiliary world models call VLN-BERT's ``final_action``
    # path, which requires CrossPredState to be constructed with the model.
    # Keep the legacy configuration name because it is consumed by
    # models/vlnbert_init.py and existing checkpoints.
    args.cvae_pre_ns = args.use_world_model or args.use_spm_dest_room

    repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if args.room_type_feat_file is None:
        args.room_type_feat_file = os.path.join(
            repo_dir,
            'RT-prompt-RecBERT-main',
            'obj_stat',
            'room_type_feat.tsv',
        )

    if args.use_spm_dest_room:
        if not os.path.isfile(args.room_type_feat_file):
            raise FileNotFoundError(
                'Room-type feature file does not exist: %s' %
                args.room_type_feat_file
            )
        if args.dest_room_type_file and not os.path.isfile(
            args.dest_room_type_file
        ):
            raise FileNotFoundError(
                'Destination room-type mapping does not exist: %s' %
                args.dest_room_type_file
            )

    # Setup input paths
    ft_file_map = {
        'vitbase': 'pth_vit_base_patch16_224_imagenet.hdf5',
    }
    args.img_ft_file = os.path.join(ROOTDIR, 'R2R', 'features', ft_file_map[args.features])

    obj_ft_file_map = {
        'vitbase': 'obj.avg.top3.min80_vit_base_patch16_224_imagenet.hdf5',
    }
    args.obj_ft_file = os.path.join(ROOTDIR, 'REVERIE', 'features', obj_ft_file_map[args.obj_features])
    
    args.connectivity_dir = os.path.join(ROOTDIR, 'R2R', 'connectivity')
    args.scan_data_dir = os.path.join(ROOTDIR, 'Matterport3D', 'v1_unzip_scans')

    args.anno_dir = os.path.join(ROOTDIR, 'REVERIE', 'annotations')

    # Build paths
    args.ckpt_dir = os.path.join(args.output_dir, 'ckpts')
    args.log_dir = os.path.join(args.output_dir, 'logs')
    args.pred_dir = os.path.join(args.output_dir, 'preds')

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)

    return args
