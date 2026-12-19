import contextlib
import glob
import io
import os
import tempfile
import unittest

import numpy as np

import map_tags


def make_tags_dict():
    return {
        'Action': {1, 2},
        'RPG': {2, 3},
        'Rogue-like': {3},
    }


class TestMapTagsMethods(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.previous_cwd = os.getcwd()
        os.chdir(self.tmp_dir.name)

    def tearDown(self):
        os.chdir(self.previous_cwd)
        self.tmp_dir.cleanup()

    def test_filter_chosen_tags(self):
        tags = ['Action', 'RPG', 'Strategy']
        chosen_tags_set = {'Action', 'Missing'}
        result = map_tags.filter_chosen_tags(chosen_tags_set, tags)
        self.assertEqual(result, {'Action'})

    def test_display_tags_containing_specific_word(self):
        tags = ['Action', 'Rogue-like', 'RPG']
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            map_tags.display_tags_containing_specific_word(tags, 'rogue')
        self.assertIn('Rogue-like', buf.getvalue())
        self.assertNotIn('Action', buf.getvalue())

    def test_generate_steam_spy_data_with_tags(self):
        data, tags = map_tags.generate_steam_spy_data_with_tags(make_tags_dict())
        self.assertEqual(tags, ['Action', 'RPG', 'Rogue-like'])
        self.assertEqual(set(data.keys()), {1, 2, 3})
        self.assertEqual(data[1], [0])
        self.assertEqual(data[2], [0, 1])
        self.assertEqual(data[3], [1, 2])

    def test_get_adjacency_matrix(self):
        data, tags = map_tags.generate_steam_spy_data_with_tags(make_tags_dict())

        expected_adjacency = np.array(
            [
                [0, 1, 0],
                [1, 0, 1],
                [0, 1, 0],
            ],
        )
        expected_counter = np.array([2, 2, 1])

        matrix, counter = map_tags.get_adjacency_matrix(data, tags)
        self.assertTrue(np.allclose(matrix, expected_adjacency / expected_adjacency.sum()))
        self.assertTrue(np.array_equal(counter, expected_counter))

        # A second call must reload the cached files and return the same result
        matrix_reloaded, counter_reloaded = map_tags.get_adjacency_matrix(data, tags)
        self.assertTrue(np.allclose(matrix_reloaded, matrix))
        self.assertTrue(np.array_equal(counter_reloaded, counter))
        self.assertTrue(glob.glob('tags_adjacency_matrix_*.txt'))
        self.assertTrue(glob.glob('tags_counter_*.txt'))

    def test_get_tag_joint_game_matrix(self):
        data, tags = map_tags.generate_steam_spy_data_with_tags(make_tags_dict())

        matrix = map_tags.get_tag_joint_game_matrix(data, tags)
        self.assertEqual(matrix.shape, (3, 3))
        column_tag_sets = sorted(
            frozenset(np.nonzero(matrix[:, j])[0].tolist())
            for j in range(matrix.shape[1])
        )
        self.assertEqual(
            column_tag_sets,
            [frozenset({0}), frozenset({0, 1}), frozenset({1, 2})],
        )

        matrix_reloaded = map_tags.get_tag_joint_game_matrix(data, tags)
        self.assertTrue(np.array_equal(matrix_reloaded, matrix))
        self.assertTrue(glob.glob('tag_joint_game_matrix_*.txt'))

    def test_compute_tsne_mapping_of_steam_tags(self):
        rng = np.random.RandomState(0)
        num_tags = 60
        tag_joint_game_matrix = rng.randint(0, 2, size=(num_tags, num_tags)).astype(float)
        tags_adjacency_matrix = rng.rand(num_tags, num_tags)

        X = map_tags.compute_tsne_mapping_of_steam_tags(
            tags_adjacency_matrix,
            tag_joint_game_matrix,
            use_data_directly_as_input=True,
        )
        self.assertEqual(X.shape, (num_tags, 2))

        X = map_tags.compute_tsne_mapping_of_steam_tags(
            tags_adjacency_matrix,
            None,
            use_data_directly_as_input=False,
        )
        self.assertEqual(X.shape, (num_tags, 2))

    @staticmethod
    def make_display_inputs():
        tags = ['a', 'b', 'c', 'd', 'e', 'f']
        rng = np.random.RandomState(0)
        X = rng.rand(len(tags), 2)
        adjacency = np.ones((len(tags), len(tags))) - np.eye(len(tags))
        counter = np.arange(1, len(tags) + 1, dtype=float) * 10
        return tags, X, adjacency, counter

    def test_optimize_display_with_chosen_tags(self):
        tags, X, adjacency, counter = self.make_display_inputs()
        map_tags.optimize_display(
            X.copy(),
            {'c'},
            tags,
            adjacency.copy(),
            counter.copy(),
            perform_trimming=True,
            output_filename='map_chosen.png',
        )
        self.assertTrue(os.path.exists('map_chosen.png'))

    def test_optimize_display_with_empty_chosen_tags(self):
        tags, X, adjacency, counter = self.make_display_inputs()
        map_tags.optimize_display(
            X.copy(),
            set(),
            tags,
            adjacency.copy(),
            counter.copy(),
            perform_trimming=True,
            output_filename='map_empty.png',
        )
        self.assertTrue(os.path.exists('map_empty.png'))

    def test_optimize_display_without_trimming(self):
        tags, X, adjacency, counter = self.make_display_inputs()
        map_tags.optimize_display(
            X.copy(),
            {'c'},
            tags,
            adjacency.copy(),
            counter.copy(),
            perform_trimming=False,
            output_filename='map_full.png',
        )
        self.assertTrue(os.path.exists('map_full.png'))

    def test_clean_cache(self):
        for filename in (
            'tags_adjacency_matrix_ab12cd34.txt',
            'tags_counter_ab12cd34.txt',
            'tag_joint_game_matrix_ab12cd34.txt',
        ):
            with open(filename, 'w') as f:
                f.write('1')
        with open('unrelated.txt', 'w') as f:
            f.write('1')

        removed = map_tags.clean_cache()

        self.assertEqual(removed, 3)
        self.assertFalse(glob.glob('tags_adjacency_matrix_*.txt'))
        self.assertFalse(glob.glob('tags_counter_*.txt'))
        self.assertFalse(glob.glob('tag_joint_game_matrix_*.txt'))
        self.assertTrue(os.path.exists('unrelated.txt'))

    def test_parse_args_defaults(self):
        args = map_tags.parse_args([])
        self.assertIsNone(args.word)
        self.assertFalse(args.use_similarity_matrix)
        self.assertFalse(args.no_trimming)
        self.assertEqual(args.output, 'steam_tag_map.png')
        self.assertFalse(args.clean_cache)

    def test_parse_args_custom(self):
        args = map_tags.parse_args(
            [
                '--word',
                'rogue',
                '--use-similarity-matrix',
                '--no-trimming',
                '--output',
                'map.png',
                '--clean-cache',
            ],
        )
        self.assertEqual(args.word, 'rogue')
        self.assertTrue(args.use_similarity_matrix)
        self.assertTrue(args.no_trimming)
        self.assertEqual(args.output, 'map.png')
        self.assertTrue(args.clean_cache)


if __name__ == '__main__':
    unittest.main()
