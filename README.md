# SnoopDog

Le dépôt contient le firmware Waveshare d'origine, la simulation ROS 2 Jazzy / Gazebo et les travaux MuJoCo et RL.

- `firmware/esp32/` : sources constructeur WAVEGO Pro, révision indiquée dans `UPSTREAM_COMMIT`. La dépendance INA219 est fixée à la version 1.3.8 pour compiler ces sources.
- `ros2_ws/` : scène Gazebo, description du robot et lancement ROS 2.
- `simulation/`, `training/`, `policies/`, `assets/` et `configs/` : modèle MuJoCo et infrastructure d'entraînement et d'évaluation.
- `calibration/` : paramètres relevés sur ce robot. `runs/` contient les checkpoints et résultats locaux et est ignoré par Git.

Utiliser l'environnement Python existant :

```bash
source /home/adembch/venvs/robotics/bin/activate
./scripts/build_ros.sh
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
ros2 launch snoop_bringup arena.launch.py
```

La scène Gazebo et le modèle MuJoCo restent des simulations provisoires. Le firmware constructeur est indépendant des anciens pilotes et contrôleurs expérimentaux.
