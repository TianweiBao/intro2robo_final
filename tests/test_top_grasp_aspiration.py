import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipette_sim.serial_pipette import DryActuator, LegacyCyclePipette, SerialPipette
from pipette_sim.top_grasp_aspiration import (cycle_plan,qualification_blockers,
    execute_aspiration_cycle,claim_hover_cycle,open_motor,validate_vertical_paths)

ROOT=Path(__file__).resolve().parents[1]
HOVER=json.loads((ROOT/'config/top_grasp_hover.json').read_text())
OPTIONS=json.loads((ROOT/'config/top_grasp_aspiration_candidate.json').read_text())


class Robot:
    def __init__(self):
        self.pose=dict(x_m=.300,y_m=.050,z_m=.25161,theta_x_deg=180.,theta_y_deg=0.,theta_z_deg=90.)
        self.commanded_gap=.0001
        self.moves=[];self.stops=0;self.fault=False;self.bad_descent=False;self.fail_withdraw=False

    def read_pair(self):
        return dict(self.pose,z_m=self.pose['z_m']+self.commanded_gap),dict(self.pose)

    def joints_deg(self):return [0]*6
    def check_faults(self):
        if self.fault:raise ValueError('test fault')
    def tool_configuration(self):return HOVER['tool']['expected_kortex_tool_transform']
    def stop(self):self.stops+=1
    def move_cartesian(self,target,speed,monitor):
        monitor()
        self.moves.append((dict(target),speed))
        if len(self.moves)==2 and self.fail_withdraw:raise ValueError('withdraw failure')
        self.pose=dict(target,z_m=target['z_m']-self.commanded_gap)
        if len(self.moves)==1 and self.bad_descent:self.pose['y_m']+=.002
        monitor()


class Clock:
    def __init__(self):self.t=0.
    def now(self):return self.t
    def pause(self,seconds):self.t+=seconds


class Wire:
    def __init__(self,clock,events,*,reply=True):
        self.clock=clock;self.events=events;self.reply=reply;self.pending=False
        self.writes=[];self.closed=False;self.on_write=lambda:None
    def write(self,data):
        self.writes.append(data);self.pending=True;self.events.append('motor_write');self.on_write()
    def readline(self):
        self.clock.pause(.1)
        if self.pending and self.reply:self.pending=False;return b'Cycle complete\n'
        return b''
    def reset_input_buffer(self):pass
    def close(self):self.closed=True;self.events.append('motor_close')


class AspirationTests(unittest.TestCase):
    def setUp(self):
        (ROOT/'tmp').mkdir(exist_ok=True)
        self.robot=Robot();self.clock=Clock();self.events=[];self.wire=Wire(self.clock,self.events)
        self.options=copy.deepcopy(OPTIONS)
        self.options.pop('operator_verified_path',None)
        self.options['motor_firmware']='legacy'  # these tests drive the legacy adapter; see PocCycleTest
        self.options['hardware_measurements'].update(payload_kg=.4,tube_inner_diameter_mm=17.,
            tip_diameter_at_rim_mm=3.,verified_safe_insertion_depth_mm=25.,
            independent_rim_height_error_mm=.5,full_stroke_bench_test_evidence='bench test report')
        self.calibration=dict(scope='top_grasp_vertical_pipette_tip_calibration',tip_in_tool_m=[0,0,.060],
            accepted=True,grade='standard',insertion_qualified=True,
            residual_rms_mm=.2,residual_max_mm=.4,residual_max_z_mm=.3,
            kortex_tool_transform=HOVER['tool']['expected_kortex_tool_transform'])
        self.rim=[.300,.050,.18161];self.report={};self.prompts=[];self.factory_calls=0

    def factory(self,monitor):
        self.factory_calls+=1;self.events.append('motor_open')
        return LegacyCyclePipette(self.wire,monitor=monitor,clock=self.clock.now,pause=self.clock.pause)

    def execute(self,answer='ASPIRATE',confirm=None,validator=None,claim=None):
        def approve(prompt):
            self.events.append('approval');self.prompts.append(prompt)
            return answer
        def routes(*args):
            self.events.append('route_check');return {'insert':{},'withdraw':{}}
        def claim_default():self.events.append('claim')
        return execute_aspiration_cycle(self.robot,self.rim,self.calibration,HOVER,self.options,
            self.report,lambda:None,settle=lambda monitor:(monitor(),self.robot.read_pair()[1])[1],
            motor_factory=self.factory,confirm=confirm or approve,
            route_validator=validator or routes,claim=claim or claim_default,clock=self.clock.now)

    def test_depth_is_below_rim_not_hover_travel(self):
        p=cycle_plan(self.robot.pose,self.rim,[0,0,.06],self.options)
        self.assertAlmostEqual(p['hover_clearance_mm'],10.)
        self.assertAlmostEqual(p['downward_travel_mm'],30.)
        self.assertAlmostEqual(p['inserted_tip_m'][2],.16161)
        self.assertEqual(p['inserted_tool_xyz_m'][:2],[.3,.05])

    def test_approval_then_one_real_legacy_byte_and_return_without_reset(self):
        initial=self.robot.read_pair()
        result=self.execute()
        self.assertEqual(result['status'],'aspiration_command_completed_at_hover')
        self.assertEqual(self.wire.writes,[b'1'])
        self.assertEqual(len(self.robot.moves),2)
        self.assertEqual(self.robot.moves[-1][0],initial[0])
        self.assertAlmostEqual(self.robot.pose['z_m'],initial[1]['z_m'])
        self.assertTrue(result['full_stroke_command_completed'])
        self.assertFalse(result['actual_volume_verified'])
        self.assertFalse(result['actuator_stop_supported'])
        self.assertLess(self.events.index('approval'),self.events.index('motor_open'))
        self.assertLess(self.events.index('claim'),self.events.index('motor_open'))
        self.assertTrue(self.wire.closed)
        self.assertIn('20 mm BELOW RIM',self.prompts[0])
        self.assertIn('30.00 mm down',self.prompts[0])

    def test_cancel_sends_no_motion_or_motor_connection_or_claim(self):
        for answer in ('','no','aspirate'):
            with self.subTest(answer=answer):
                self.execute(answer)
                self.assertEqual(self.report['status'],'cycle_cancelled_at_hover')
                self.assertEqual(self.factory_calls,0)
                self.assertEqual(self.robot.moves,[])
                self.assertNotIn('claim',self.events)

    def test_eof_at_permission_is_cancellation(self):
        def eof(prompt):raise EOFError()
        self.execute(confirm=eof)
        self.assertEqual(self.report['status'],'cycle_cancelled_at_hover')
        self.assertEqual(self.factory_calls,0)

    def test_hover_only_calibration_and_overload_refuse_before_approval(self):
        self.calibration.update(grade='hover_only',insertion_qualified=False)
        self.options['hardware_measurements']['payload_kg']=.68
        with self.assertRaisesRegex(ValueError,'Insertion refused'):self.execute()
        self.assertEqual(self.events,[])
        self.assertEqual(self.robot.moves,[])
        self.assertTrue(any('payload' in b for b in self.report['qualification_blockers']))

    def test_robot_moved_while_waiting_does_not_connect_motor(self):
        def moved(prompt):self.robot.pose['x_m']+=.001;return 'ASPIRATE'
        with self.assertRaisesRegex(ValueError,'while awaiting'):self.execute(confirm=moved)
        self.assertEqual(self.factory_calls,0)
        self.assertEqual(self.robot.moves,[])

    def test_native_or_model_route_rejection_precedes_approval(self):
        def bad(*args):raise ValueError('model route failed')
        with self.assertRaisesRegex(ValueError,'model route'):self.execute(validator=bad)
        self.assertEqual(self.factory_calls,0)
        self.assertNotIn('approval',self.events)

    def test_insert_deviation_prevents_motor_cycle_and_automatic_recovery(self):
        self.robot.bad_descent=True
        with self.assertRaisesRegex(ValueError,'vertical insertion corridor'):self.execute()
        self.assertEqual(len(self.robot.moves),1)
        self.assertEqual(self.wire.writes,[])
        self.assertGreater(self.robot.stops,0)
        self.assertFalse(self.report['recovery_motion_sent'])

    def test_aspiration_timeout_is_not_retried_or_followed_by_blind_withdrawal(self):
        self.wire.reply=False
        with self.assertRaises(TimeoutError):self.execute()
        self.assertEqual(self.wire.writes,[b'1'])
        self.assertEqual(len(self.robot.moves),1)
        self.assertTrue(self.report['legacy_cycle_may_continue'])
        self.assertFalse(self.report['aspiration_command_completed'])

    def test_fault_during_legacy_cycle_does_not_send_another_byte(self):
        self.wire.on_write=lambda:setattr(self.robot,'fault',True)
        with self.assertRaisesRegex(ValueError,'test fault'):self.execute()
        self.assertEqual(self.wire.writes,[b'1'])
        self.assertEqual(len(self.robot.moves),1)
        self.assertTrue(self.report['legacy_cycle_may_continue'])

    def test_withdraw_failure_does_not_reaspirate_or_dispense(self):
        self.robot.fail_withdraw=True
        with self.assertRaisesRegex(ValueError,'withdraw failure'):self.execute()
        self.assertEqual(self.wire.writes,[b'1'])
        self.assertTrue(self.report['aspiration_command_completed'])
        self.assertFalse(self.report['return_to_initial_hover'])

    def test_claim_failure_prevents_any_actuation(self):
        def already_used():raise ValueError('already consumed')
        with self.assertRaisesRegex(ValueError,'already consumed'):self.execute(claim=already_used)
        self.assertEqual(self.factory_calls,0)
        self.assertEqual(self.robot.moves,[])

    def test_depth_caps_and_too_little_clearance_reject(self):
        for depth in (0,-1,21,float('nan')):
            self.options['insertion_depth_below_rim_mm']=depth
            with self.subTest(depth=depth),self.assertRaises(ValueError):
                cycle_plan(self.robot.pose,self.rim,[0,0,.06],self.options)
        self.options['insertion_depth_below_rim_mm']=20.
        with self.assertRaisesRegex(ValueError,'clear hover'):
            cycle_plan(dict(self.robot.pose,z_m=.244),self.rim,[0,0,.06],self.options)

    def test_missing_geometry_stroke_or_height_evidence_blocks(self):
        missing=copy.deepcopy(OPTIONS)
        missing['hardware_measurements'].update(payload_kg=None,full_stroke_bench_test_evidence=None)
        blockers=qualification_blockers(self.calibration,missing)
        self.assertTrue(any('tube_inner' in b for b in blockers))
        self.assertTrue(any('full-stroke' in b for b in blockers))
        self.assertTrue(any('height' in b for b in blockers))

    def test_operator_gate_accepts_hover_xy_calibration_but_not_missing_depth_or_overload(self):
        self.options['alignment_verification']='operator_at_hover'
        self.calibration.update(grade='hover_only',insertion_qualified=False,residual_rms_mm=1.53,residual_max_mm=2.23)
        self.assertEqual(qualification_blockers(self.calibration,self.options),[])
        self.execute()
        self.assertTrue(self.report['operator_alignment_confirmed'])
        self.assertIn('OPERATOR ALIGNMENT',self.prompts[0])
        self.options['hardware_measurements']['payload_kg']=.68
        self.options['hardware_measurements']['independent_rim_height_error_mm']=None
        blockers=qualification_blockers(self.calibration,self.options)
        self.assertTrue(any('payload' in b for b in blockers))
        self.assertTrue(any('height' in b for b in blockers))

    def test_operator_alignment_holds_actual_hover_xy_instead_of_chasing_model_error(self):
        self.options['alignment_verification']='operator_at_hover'
        p=cycle_plan(self.robot.pose,[.304,.05,.18161],[0,0,.06],self.options)
        self.assertAlmostEqual(p['model_tip_vs_rim_xy_mm'],4)
        self.assertEqual(p['inserted_tip_m'][:2],p['hover_tip_m'][:2])
        self.assertEqual(p['inserted_tool_xyz_m'][:2],[.3,.05])

    def test_verified_path_uses_relative_thirty_mm_travel_without_fabricating_z_calibration(self):
        self.options['alignment_verification']='operator_at_hover'
        self.options['operator_verified_path']=copy.deepcopy(OPTIONS['operator_verified_path'])
        self.options['_tip_calibration_sha256']=self.options['operator_verified_path']['tip_calibration_sha256']
        self.calibration.update(grade='hover_only',insertion_qualified=False,residual_rms_mm=1.53,
                                residual_max_mm=2.23,residual_max_z_mm=2.)
        self.options['hardware_measurements'].update(tube_inner_diameter_mm=None,tip_diameter_at_rim_mm=None,
            verified_safe_insertion_depth_mm=None,independent_rim_height_error_mm=None)
        self.assertEqual(qualification_blockers(self.calibration,self.options),[])
        p=cycle_plan(self.robot.pose,[.3,.05,.17761],[0,0,.06],self.options)
        self.assertAlmostEqual(p['calibrated_hover_clearance_mm'],14.)
        self.assertAlmostEqual(p['downward_travel_mm'],30.)
        self.assertEqual(p['depth_reference'],'operator_confirmed_hover_clearance')
        self.assertAlmostEqual(p['rim_base_m'][2],.18161)
        self.assertAlmostEqual(p['reference_rim_base_m'][2],.17761)
        self.execute()
        self.assertEqual(self.wire.writes,[b'1'])
        self.assertEqual(self.calibration['grade'],'hover_only')
        self.assertFalse(self.calibration['insertion_qualified'])

    def test_verified_geometry_still_retains_payload_and_actuator_evidence_checks(self):
        options=copy.deepcopy(OPTIONS)
        options['hardware_measurements'].update(payload_kg=None,full_stroke_bench_test_evidence=None)
        options['alignment_verification']='operator_at_hover'
        options['_tip_calibration_sha256']=options['operator_verified_path']['tip_calibration_sha256']
        calibration=dict(self.calibration,grade='hover_only',insertion_qualified=False,residual_rms_mm=1.53,residual_max_mm=2.23)
        blockers=qualification_blockers(calibration,options)
        self.assertEqual(len(blockers),2)
        self.assertTrue(any('payload' in b for b in blockers))
        self.assertTrue(any('full-stroke' in b for b in blockers))
        # Physical confirmations don't change the default calibrated mode.
        options['alignment_verification']='calibrated'
        self.assertTrue(any('tip calibration' in b for b in qualification_blockers(calibration,options)))

    def test_path_confirmation_rejects_changed_tip_or_unconfirmed_depth(self):
        self.options['alignment_verification']='operator_at_hover'
        self.options['operator_verified_path']=copy.deepcopy(OPTIONS['operator_verified_path'])
        with self.assertRaisesRegex(ValueError,'different tip calibration'):
            cycle_plan(self.robot.pose,self.rim,[0,0,.06],self.options)
        self.options['_tip_calibration_sha256']=self.options['operator_verified_path']['tip_calibration_sha256']
        self.options['operator_verified_path']['safe_depth_below_rim_mm']=10
        with self.assertRaisesRegex(ValueError,'operator-confirmed clear path'):
            cycle_plan(self.robot.pose,self.rim,[0,0,.06],self.options)

    def test_same_hover_claim_cannot_be_replayed(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as name:
            root=Path(name);hover=root/'outputs/hover/plan.json';cycle=root/'outputs/cycle/report.json'
            claim_hover_cycle(root,hover,cycle)
            with self.assertRaisesRegex(ValueError,'already has'):claim_hover_cycle(root,hover,cycle)

    def test_motor_connection_initialization_itself_sends_no_legacy_cycle(self):
        motor=open_motor('/dev/fake','legacy',lambda:None,clock=self.clock.now,pause=self.clock.pause,
                         serial_factory=lambda *a,**k:self.wire)
        self.assertEqual(self.wire.writes,[])
        motor.close()

    def test_poc_phases_prepare_before_insertion_and_never_reset_on_return(self):
        self.options['motor_firmware']='poc'
        robot=self.robot
        class Motor:
            protocol='PIPETTE_POC_V1'
            commands=[]
            def prepare(m):
                self.assertEqual(len(robot.moves),0)
                m.commands.append({'operation':'PREPARE'})
            def aspirate(m):
                self.assertEqual(len(robot.moves),1)
                m.commands.append({'operation':'ASPIRATE'})
            def wait(m,seconds):pass
            def stop(m):m.commands.append({'operation':'STOP'})
            def close(m):pass
        motor=Motor()
        self.factory=lambda monitor:motor
        self.execute()
        self.assertEqual([c['operation'] for c in motor.commands],['PREPARE','ASPIRATE'])

    def test_real_model_checks_insertion_and_return_not_only_endpoint(self):
        from pipette_sim.top_grasp import ArmModel,plan_top_grasp_hover,pose_rotation
        from tests.test_top_grasp import START_DEG
        model=ArmModel()
        p,_=plan_top_grasp_hover(model,START_DEG,[.4,-.014,.18161],[0,0,.06],HOVER)
        plan=cycle_plan(p['hover_tool_pose'],[.4,-.014,.18161],[0,0,.06],self.options)
        class Native:
            def joints_deg(self):return p['hover_joints_deg']
            def native_ik(self,pose,guess):return model.ik(guess,[pose[k] for k in ('x_m','y_m','z_m')],pose_rotation(pose))[0]
        routes=validate_vertical_paths(Native(),plan,np.array([0,0,.06]),HOVER,self.options,model=model)
        self.assertEqual(set(routes),{'insert','withdraw'})
        self.assertGreaterEqual(routes['insert']['model']['samples'],29)
        self.assertGreaterEqual(routes['withdraw']['model']['min_joint_margin_deg'],HOVER['limits']['min_joint_margin_deg'])

    def test_standalone_refuses_unqualified_execute_before_robot_or_motor_open(self):
        import hashlib
        from scripts import run_top_grasp_aspiration as cli
        from scripts import plan_top_grasp_hover as hover_cli
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            root=Path(directory)
            def write(name,value):
                p=root/name;p.write_text(json.dumps(value));return p
            def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
            intrinsic=write('intrinsics.json',{})
            registration=write('registration.json',{})
            settings=copy.deepcopy(HOVER)
            settings['overhead'].update(intrinsics=str(intrinsic),registration=str(registration),rim_xy_correction={'enabled':False})
            config=write('config.json',settings)
            tip=write('tip.json',dict(self.calibration,grade='hover_only',insertion_qualified=False))
            source=write('hover.json',dict(scope='top_grasp_vertical_pipette_hover_plan',status='hover_reached_inspect_alignment',
                execution=dict(status='hover_reached_inspect_alignment',final_tool_pose=self.robot.pose),
                target={'rim_base_m':self.rim},config=str(config),config_sha256=digest(config),
                tip={'path':str(tip),'sha256':digest(tip)},overhead_intrinsics_sha256=digest(intrinsic),
                overhead_registration_sha256=digest(registration)))
            argv=['run_top_grasp_aspiration.py','--hover-report',str(source),'--execute','--motor-port','DO_NOT_OPEN',
                  '--output-dir',str(root/'result')]
            with patch('sys.argv',argv),patch.object(hover_cli,'KortexTopGrasp') as connection,patch.object(cli,'open_motor') as motor:
                self.assertEqual(cli.main(),2)
                connection.assert_not_called();motor.assert_not_called()
            tip.write_text(tip.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'Tip calibration changed'):cli.load_hover_context(source)


if __name__=='__main__':unittest.main()

class PocWire:
    """servo_reader_poc.ino: replies only after the (simulated) servo finishes."""
    def __init__(self,clock,events):
        self.clock=clock;self.events=events;self.queue=[];self.closed=False
    def write(self,data):
        line=data.decode().strip();self.events.append('serial:'+line)
        if line=='HELLO':self.queue.append('OK HELLO PIPETTE_POC_V1')
        else:
            ident,verb=line.split();self.clock.pause(2.8)
            self.queue.append(f'OK {ident} {verb} {2200 if verb in ("PREPARE","DISPENSE") else 800}')
    def readline(self):
        self.clock.pause(.1)
        return (self.queue.pop(0)+'\n').encode() if self.queue else b''
    def reset_input_buffer(self):pass
    def close(self):self.closed=True


class PocCycleTest(unittest.TestCase):
    setUp=AspirationTests.setUp
    execute=AspirationTests.execute

    def test_poc_prepares_in_air_aspirates_inserted_then_withdraws(self):
        self.options['motor_firmware']='poc'
        wire=PocWire(self.clock,self.events)
        robot=self.robot
        original=robot.move_cartesian
        def move(target,speed,monitor):
            self.events.append(f'move_z:{target["z_m"]:.5f}');original(target,speed,monitor)
        robot.move_cartesian=move
        self.factory=lambda monitor:SerialPipette(wire,monitor=monitor,clock=self.clock.now,pause=self.clock.pause)
        report=self.execute()
        self.assertEqual(report['status'],'aspiration_command_completed_at_hover')
        order=[e for e in self.events if e.startswith(('serial:','move_z'))]
        self.assertEqual(order[0],'serial:HELLO')
        self.assertEqual(order[1],'serial:1 PREPARE')
        self.assertTrue(order[2].startswith('move_z'))   # insert only after the in-air press completed
        self.assertEqual(order[3],'serial:2 ASPIRATE')
        self.assertTrue(order[4].startswith('move_z'))   # withdraw only after release completed
        self.assertEqual(len(order),5)
        self.assertAlmostEqual(robot.moves[0][0]['z_m']-robot.moves[1][0]['z_m'],-.030,places=6)
        self.assertTrue(wire.closed)

    def test_dry_actuator_runs_motion_without_any_serial(self):
        self.options['motor_firmware']='poc'
        motors=[]
        def factory(monitor):
            motor=DryActuator('PIPETTE_POC_V1',monitor=monitor,clock=self.clock.now,pause=self.clock.pause)
            motors.append(motor);return motor
        self.factory=factory
        report=self.execute()
        self.assertEqual(report['status'],'aspiration_command_completed_at_hover')
        self.assertEqual([c['operation'] for c in motors[0].commands],['PREPARE','ASPIRATE'])
        self.assertTrue(all(c['status']=='dry_no_command_sent' for c in motors[0].commands))
        self.assertEqual(len(self.robot.moves),2)

