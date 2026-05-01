#!/usr/bin/env python3


import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np
import torch
import trimesh.transformations as tra
import os
import time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseArray, PoseStamped

# TF 관련 라이브러리
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_pose

# GraspGen 라이브러리
from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
from easydict import EasyDict as edict

# ▼▼▼ 서비스 Import (패키지명: inha_interfaces) ▼▼▼
from inha_interfaces.srv import GraspgenEnable

class GraspGenInferenceNode(Node):
    def __init__(self):
        super().__init__('graspgen_inference_node')
        
        # ==================== Parameters ====================
        self.declare_parameter('config_path', '/home/GraspGen/GraspGenModels/checkpoints/graspgen_franka_panda.yml')
        self.declare_parameter('robot_base_frame', 'link_torso_2')
        self.declare_parameter('top_k', 100)
        # ------------------------------------------------------------------
        # [Retargeting Offset] panda → RBY1 EE 정합용 후퇴 거리 [m]
        #
        #   GraspGen(franka_panda 체크포인트) 출력 pose의 원점은 panda hand
        #   "base link" frame 이고, panda 컨벤션에서는 base 로부터 +Z 로
        #   PANDA_DEPTH(=0.10527 m) 만큼 떨어진 점이 손가락 끝(TCP).
        #
        #   RBY1 의 ee_right(=tool frame) 원점에서 두 손가락 끝의 중점까지의
        #   거리는 RBY1_DEPTH(=0.13550 m). 산식:
        #     ee_right→finger_joint_origin = 0.075
        #     finger_link→box_origin       = 0.03025
        #     box 절반(=손가락 길이/2)      = 0.0605/2
        #     RBY1_DEPTH = 0.075 + 0.03025 + 0.0605/2 = 0.13550 m
        #
        #   panda finger tip 과 RBY1 finger tip 중점이 world 에서 같은 점이
        #   되도록 RBY1 ee_right 를 panda base 보다 (RBY1_DEPTH-PANDA_DEPTH)
        #   만큼 "후퇴 방향(EE 로컬 +Z)" 으로 더 뒤에 두어야 한다.
        #
        #   DEPTH_DIFF = RBY1_DEPTH - PANDA_DEPTH = +0.03023 m (≈ 3.0 cm)
        #
        #   ⚠️ 이 값에는 pregrasp standoff 가 포함되어 있지 않다. standoff
        #   는 control_client(action server) 의 PREGRASP_STANDOFF 가
        #   책임진다. 본 노드 출력은 "그리퍼가 물체 표면에 닿는 정확한
        #   grasp pose" 이며, 후속 플래닝 노드가 자기 정책에 따라
        #   추가 후퇴(standoff) 를 계산한다.
        # ------------------------------------------------------------------
        self.declare_parameter('depth_diff', 0.03023)
        self.declare_parameter('input_pc_topic', '/detection/object_pcd')
        
        # [NEW] 필터링 허용 오차 (기본값 0.15, 약 -0.15 ~ 0.15 구간은 양쪽 모두 허용)
        self.declare_parameter('y_filter_tolerance', 1.0)
        
        self.config_path = self.get_parameter('config_path').value
        self.robot_base_frame = self.get_parameter('robot_base_frame').value
        self.top_k = self.get_parameter('top_k').value
        self.depth_diff = self.get_parameter('depth_diff').value
        self.input_topic = self.get_parameter('input_pc_topic').value
        
        # 필터링 오차값 로드
        self.y_tolerance = self.get_parameter('y_filter_tolerance').value
        
        # ==================== State ====================
        self.latest_pc_numpy = None
        self.latest_pc_frame_id = None  # 최근 PC의 frame_id 캐싱
        
        # ------------------------------------------------------------------
        # [Rotation Retargeting] panda(+Z 접근) → RBY1(-Z 접근) 정합 회전
        #
        #   GraspGen 컨벤션: approach=+Z, contact=±X (franka_panda.yaml 및
        #   grasp_gen/robot.py:get_canonical_gripper_control_points 참고).
        #   RBY1 ee_right 컨벤션: approach=-Z (URDF: tool_right joint 가
        #   link_arm_6 에서 z=-0.1261 방향으로 ee_right 를 매단다).
        #
        #   X축 180° 회전(=roll 180°)을 right-multiply 하면 grasp frame 의
        #   로컬축이 뒤집혀 +Z→-Z, +Y→-Y 가 된다. 이로써 GraspGen 의 +Z
        #   approach 가 RBY1 의 -Z approach 와 일치한다.
        #
        #   ⚠️ Y축 부호도 함께 뒤집힌다. 이는 손목 카메라 자세에 영향을
        #   주므로 control_client 의 yaw flip 후처리가 이를 흡수한다.
        #   (현 시점은 단순 roll 180° 만 적용; yaw 결정은 플래닝 단계.)
        #
        #   quaternion (w=0, x=1, y=0, z=0) 표기 — wxyz 순서.
        # ------------------------------------------------------------------
        self.dq_flip_x_wxyz = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        
        # ==================== Device & Model ====================
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.sampler = None
        self._load_model()
        
        # ==================== TF Listener ====================
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # ==================== Subscribers ====================
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
        
        self.pc_sub = self.create_subscription(
            PointCloud2,
            self.input_topic,
            self.pointcloud_callback,
            qos
        )
        
        # ==================== Service Server ====================
        self.srv = self.create_service(
            GraspgenEnable, 
            '/manipulation/graspgen/enable', 
            self.enable_callback
        )
        
        # ==================== Publishers ====================
        self.candidates_pub = self.create_publisher(PoseArray, '/grasp_candidates', 10)
        self.viz_pub = self.create_publisher(PoseArray, '/filtered_grasp_poses_viz', 10)
        
        self.get_logger().info(
            f"✅ Node Ready. Tolerance={self.y_tolerance}, "
            f"depth_diff={self.depth_diff:.5f} m (panda→RBY1 retargeting). "
            f"Waiting for Service Call..."
        )

    def _load_model(self):
        """모델 로드"""
        if not os.path.exists(self.config_path):
            self.get_logger().error(f"Config missing: {self.config_path}")
            return
        try:
            cfg = load_grasp_cfg(self.config_path)
            self.sampler = GraspGenSampler(cfg)
            self.get_logger().info('Model loaded successfully.')
        except Exception as e:
            self.get_logger().error(f"Model load failed: {e}")

    def pointcloud_callback(self, msg: PointCloud2):
        """PointCloud 수신 시 캐싱만 수행 (추론은 서비스 콜백에서 동기적으로 실행)"""
        try:
            n_points = msg.width * msg.height
            pc_numpy = np.frombuffer(msg.data, dtype=np.float32).reshape(n_points, 3).copy()
            self.latest_pc_numpy = pc_numpy
            self.latest_pc_frame_id = msg.header.frame_id
        except Exception as e:
            self.get_logger().error(f"PC conversion error: {e}")

    def _run_inference(self, pc_numpy):
        """
        GraspGen 추론 수행.
        Returns: (grasps_np, order) tuple
        Raises: Exception on failure
        """
        pc_torch = torch.from_numpy(pc_numpy).float().to(self.device)
        
        if pc_torch.shape[0] > 2048:
            sel = np.random.choice(pc_torch.shape[0], 2048, replace=False)
            pc_torch = pc_torch[sel]
        
        res = self.sampler.sample(pc_torch)
        
        if isinstance(res, dict):
            grasps_t = res.get("grasps") or res.get("poses")
            scores_t = res.get("scores") or res.get("conf")
        else:
            grasps_t, scores_t = res[0], res[1]

        grasps_np = grasps_t.detach().cpu().numpy()
        scores_np = scores_t.detach().cpu().numpy().reshape(-1)
        
        order = np.argsort(-scores_np)
        if self.top_k is not None:
            order = order[:self.top_k]
        
        return grasps_np, order

    def enable_callback(self, request, response):
        """
        Service Callback - 동기적으로 추론까지 수행 후 결과 반환
        Request: string arm_id ('left', 'right', or 'auto')
        Response: bool success, string message
        """
        target = request.arm_id.lower()

        # ── 1단계: 포인트클라우드 확인 ──
        if self.latest_pc_numpy is None or self.latest_pc_frame_id is None:
            response.success = False
            response.message = "No point cloud available. Waiting for sensor data."
            self.get_logger().warn("🔕 Inference aborted: No point cloud cached.")
            return response
        
        pc_numpy = self.latest_pc_numpy.copy()
        pc_frame_id = self.latest_pc_frame_id

        # ── 2단계: TF 조회 ──
        try:
            transform_stamped = self.tf_buffer.lookup_transform(
                self.robot_base_frame,
                pc_frame_id,
                rclpy.time.Time()
            )
        except Exception as e:
            response.success = False
            response.message = f"TF lookup failed ({pc_frame_id} -> {self.robot_base_frame}): {e}"
            self.get_logger().warn(f"🔕 TF Lookup Failed: {e}")
            return response

        # ── 3단계: arm_id 결정 (auto 모드 포함) ──
        if target == 'auto':
            centroid_raw = np.mean(pc_numpy, axis=0)
            
            t = transform_stamped.transform.translation
            q = transform_stamped.transform.rotation
            q_array = [q.x, q.y, q.z, q.w]
            
            rot_matrix = Rotation.from_quat(q_array).as_matrix()
            centroid_trans = rot_matrix.dot(centroid_raw) + np.array([t.x, t.y, t.z])
            y_mean_base = centroid_trans[1]

            target = 'left' if y_mean_base > 0 else 'right'
            self.get_logger().info(f"🤖 Auto mode decided: {target} arm (Base Centroid Y = {y_mean_base:.3f})")

        if target not in ['left', 'right']:
            response.success = False
            response.message = f"Invalid arm_id: '{request.arm_id}'. Use 'left', 'right', or 'auto'."
            self.get_logger().warn(f"🔕 Service: Invalid Request ({request.arm_id}).")
            return response

        # ── 4단계: GraspGen 추론 ──
        self.get_logger().info(f"🔄 Starting GraspGen Inference for [{target}]...")
        try:
            grasps_np, order = self._run_inference(pc_numpy)
        except Exception as e:
            response.success = False
            response.message = f"Inference failed: {e}"
            self.get_logger().error(f"❌ Inference failed: {e}")
            return response

        # ── 5단계: 좌표 변환 + 필터링 ──
        final_pose_array = self._create_pose_array(grasps_np, order, transform_stamped, target)
        
        if len(final_pose_array.poses) == 0:
            response.success = False
            response.message = f"No valid grasp poses after filtering for [{target}] arm."
            self.get_logger().warn(f"⚠️ Inference succeeded but 0 poses after filtering for [{target}].")
            return response

        # ── 6단계: 발행 + 성공 응답 ──
        self.candidates_pub.publish(final_pose_array)
        self.viz_pub.publish(final_pose_array)
        
        response.success = True
        response.message = target
        self.get_logger().info(f"✅ Done. Published {len(final_pose_array.poses)} poses for [{target}] arm.")
        return response

    def _create_pose_array(self, grasps_np, order, transform, target_arm):
        """추론된 포즈를 Base 좌표계로 변환 및 필터링 (arm_id + Tolerance 적용)"""
        pose_array_msg = PoseArray()
        pose_array_msg.header.stamp = self.get_clock().now().to_msg()
        pose_array_msg.header.frame_id = self.robot_base_frame

        for i in order:
            pose_matrix = grasps_np[i]
            try:
                # 1. 좌표 변환 준비
                p = tra.translation_from_matrix(pose_matrix)
                qw, qx, qy, qz = tra.quaternion_from_matrix(pose_matrix)
                
                ps = PoseStamped()
                ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(p[0]), float(p[1]), float(p[2])
                ps.pose.orientation.w, ps.pose.orientation.x = float(qw), float(qx)
                ps.pose.orientation.y, ps.pose.orientation.z = float(qy), float(qz)
                
                transformed_ps = do_transform_pose(ps.pose, transform)
                
                q_curr = np.array([
                    transformed_ps.orientation.w, transformed_ps.orientation.x,
                    transformed_ps.orientation.y, transformed_ps.orientation.z
                ])
                
                # ------------------------------------------------------------------
                # 2. Rotation Retargeting: GraspGen(+Z approach) → RBY1(-Z approach)
                #    X축 180° (=roll 180°) right-multiply.
                #    보정 후 frame 의 +Z = RBY1 EE 의 +Z (= 후퇴 방향).
                # ------------------------------------------------------------------
                q_new = tra.quaternion_multiply(q_curr, self.dq_flip_x_wxyz)
                norm = np.linalg.norm(q_new)
                if norm > 0:
                    q_new = q_new / norm

                # 회전 행렬: 보정 후 frame 의 로컬축을 base frame 에서 본 표현
                rot = tra.quaternion_matrix(q_new)
                # 보정 후 frame 의 +Z 축 = RBY1 EE 로컬 +Z = "후퇴 방향(=approach 반대)"
                # (원본 GraspGen 의 +Z approach 가 X축 180° 으로 뒤집힌 결과)
                retreat_dir_in_base = rot[:3, 2]

                # ------------------------------------------------------------------
                # 3. Arm 별 후보 필터링 (Tolerance 적용)
                #    base frame 에서 본 retreat 축의 Y 성분으로 좌/우 분리.
                # ------------------------------------------------------------------
                if target_arm == 'left':
                    if retreat_dir_in_base[1] < -self.y_tolerance:
                        continue
                elif target_arm == 'right':
                    if retreat_dir_in_base[1] > self.y_tolerance:
                        continue

                # ------------------------------------------------------------------
                # 4. Position Retargeting: panda finger tip = RBY1 finger tip 정합
                #
                #    GraspGen pose 의 원점은 panda hand base, 그곳에서 +Z 로
                #    PANDA_DEPTH=0.10527 m 떨어진 점이 panda finger tip.
                #    RBY1 ee_right 원점에서 두 finger tip 중점까지는
                #    RBY1_DEPTH=0.13550 m (산식은 self.depth_diff 주석 참조).
                #
                #    두 tip 이 world 에서 같은 점이려면 RBY1 ee_right 를
                #    panda base 보다 (RBY1_DEPTH - PANDA_DEPTH) = depth_diff
                #    만큼 후퇴 방향(=보정 후 frame 의 +Z)으로 더 뒤에 둬야 함.
                #
                #    ⚠️ pregrasp standoff 는 여기서 더하지 않는다.
                #       후속 control_client 가 PREGRASP_STANDOFF 로 책임진다.
                # ------------------------------------------------------------------
                offset = retreat_dir_in_base * self.depth_diff
                transformed_ps.position.x += offset[0]
                transformed_ps.position.y += offset[1]
                transformed_ps.position.z += offset[2]

                transformed_ps.orientation.w = float(q_new[0])
                transformed_ps.orientation.x = float(q_new[1])
                transformed_ps.orientation.y = float(q_new[2])
                transformed_ps.orientation.z = float(q_new[3])

                pose_array_msg.poses.append(transformed_ps)

            except Exception as e:
                self.get_logger().error(f"Error: {e}")
                continue
                
        return pose_array_msg

def main(args=None):
    rclpy.init(args=args)
    node = GraspGenInferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

