import json
c = json.load(open('models/feature_config_v1.json'))
print('all_features count:', len(c['all_features']))
print(c['all_features'])
