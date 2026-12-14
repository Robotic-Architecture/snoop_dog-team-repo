# SnoopDog

SnoopDog est un robot quadrupède basé sur le **Waveshare WAVEGO Pro**. Le projet comprend le firmware constructeur, une architecture ROS 2 Jazzy et une simulation Gazebo. Les expériences d’apprentissage et de transfert vers le robot sont regroupées sur la branche `RL`.

Les schémas sont disponibles dans [Architecture_graph](Architecture_graph/) : [architecture du robot](Architecture_graph/SnoopDog_architecture_robotique.drawio) et [graphe ROS 2](Architecture_graph/SnoopDog_graphe_ROS2.drawio).

```mermaid
flowchart LR
    PC["PC Ubuntu : développement, Gazebo, RViz"]
    PI["Raspberry Pi : application et ROS 2"]
    ESP["ESP32 : firmware constructeur"]
    CAM["Caméra frontale"]
    SERVOS["Servos des pattes"]
    PC <-->|"Wi-Fi ou Ethernet"| PI
    CAM --> PI
    PI <-->|"UART"| ESP
    ESP <--> SERVOS
```

La Raspberry traite la caméra et transmet les commandes à l’ESP32. Le PC sert au développement et à la simulation : Gazebo et RViz ne tournent pas sur la Raspberry. Certains packages ROS 2 constituent encore des bases pour de futures fonctions, notamment la localisation ArUco et la supervision complète.

## Organisation

- `firmware/esp32/` : sources du firmware constructeur ; la révision d’origine est indiquée dans `UPSTREAM_COMMIT`.
- `ros2_ws/` : packages ROS 2, description du robot, scène Gazebo et scripts pour la Raspberry.
- `simulation/`, `assets/` : modèle et outils partagés de simulation, dont les éléments utilisés par Gazebo.
- `training/`, `policies/`, `configs/` : infrastructure d’apprentissage ; les travaux expérimentaux complémentaires sont sur `RL`.
- `calibration/` : paramètres propres au robot à préserver.
- `tests/` : tests du projet.

## Installation et simulation

Sur Ubuntu avec ROS 2 Jazzy et Gazebo, utiliser l’environnement Python existant :

```bash
cd ~/Documents/GitHub/snoop_dog-team-repo
source /home/adembch/venvs/robotics/bin/activate
./scripts/build_ros.sh
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
```

Lancer Gazebo et RViz :

```bash
ros2 launch snoopdog_bringup snoopdog.launch.py \
  backend:=gazebo gazebo_gui:=true rviz:=true
```

L’arène mesure environ **2,06 m × 1,49 m**. Elle contient douze ArUco distincts et le robot possède une caméra frontale simulée. La physique est provisoire. Pour lancer le parcours rectangulaire temporisé en simulation, ajouter `mission:=open_loop` à la commande.

## Robot réel : suivi de ligne

Connecter le PC au réseau Snoop, puis lancer :

```bash
cd ~/Documents/GitHub/snoop_dog-team-repo
source /home/adembch/venvs/robotics/bin/activate
./ros2_ws/pi/suivre-ligne-sans-affichage
```

La mission tourne sur la Raspberry et utilise la caméra du robot. Elle peut démarrer dès que la ligne est détectée. `Ctrl+C` demande son arrêt. Si nécessaire, depuis un autre terminal :

```bash
ssh ws@192.168.50.5 '~/snoopdog-ros2/pi/snoopdog-stop'
```

L’adresse ci-dessus est celle utilisée lors des essais Wi-Fi ; elle peut changer. Le lanceur utilise une clé SSH enregistrée. Une perte de connexion peut empêcher de confirmer l’arrêt à distance. Le suivi doit être revérifié après un changement de firmware ou de configuration ; retirer le cache de la caméra avant utilisation.

## Firmware et données

Le firmware constructeur est dans `firmware/esp32/` et se construit avec sa configuration PlatformIO. L’application sauvegardée avant les essais RL a été restaurée sur l’ESP32, avec vérification de l’écriture. Lors d’un flash, préserver LittleFS et les calibrations : ils contiennent les réglages du robot.

Les checkpoints dans `runs/`, les sauvegardes dans `backups/`, les résultats locaux, les environnements Python et les builds sont ignorés par Git. **Un push ne les transfère pas** : les conserver séparément. Les calibrations déjà suivies restent dans le dépôt.

Sur la branche `RL`, la référence Puppy peut être évaluée en simulation après récupération de son dépôt :

```bash
git clone https://github.com/Chortine/Puppy-Locomotion.git references/Puppy-Locomotion
git -C references/Puppy-Locomotion checkout b3e29f9c47a7b2949a85f15db8ae89cb71c40731
python -m training.evaluate_puppy_reference \
  --repo references/Puppy-Locomotion \
  --model references/Puppy-Locomotion/real_deployment/model/model_4000.pt
```

Ce test utilise MuJoCo ; il ne commande pas le robot. Le firmware de télémétrie et les contrôleurs réels de la branche `RL` sont expérimentaux et distincts du firmware constructeur.

Tests principaux :

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests
```

Voir [LICENSE](LICENSE) pour la licence du dépôt ; les sources constructeur conservent leur propre licence.
